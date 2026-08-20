"""Statistical anomaly detection on engineered invoice features.

Duplicate detection (src/duplicates.py) only catches invoices that resemble
*another* invoice. A lot of real AP fraud doesn't have a sibling to compare
against at all — a fabricated one-off invoice, an amount padded past a
vendor's normal range, an invoice submitted at 2am on a Sunday. This module
catches that class: it profiles each vendor's "normal" behavior from the
data itself and flags invoices that don't fit it, using an Isolation Forest
over interpretable engineered features (chosen an isolation forest over a
deep autoencoder deliberately: with a few hundred to a few thousand
invoices and under a dozen features, a forest is easier to reason about,
needs no tuning of network architecture, and its `feature` inputs can be
inspected directly for the "why" the scoring layer has to report).

Engineered features, and the AP-fraud reasoning behind each:
  - amount_zscore_vs_vendor: how far this amount sits from the *vendor's
    own* historical mean, in std devs — a $5,000 invoice is unremarkable
    for one vendor and alarming for another; nothing here works off the
    raw amount alone.
  - is_round_number: genuine invoices almost always carry cents-level noise
    (unit pricing, tax); an exact $1,000.00 is a classic fabrication tell.
  - submission_lag_days: invoice_date-to-submission_date gap; a very long
    or negative lag deviates from normal AP processing rhythm.
  - days_since_vendor_last_invoice: an invoice arriving unusually soon
    after the same vendor's last one can indicate a resubmission attempt
    that duplicate detection's date window didn't catch (e.g. because
    duplicates.py's text signals were dodged more cleverly than a name/desc
    edit).
  - vendor_invoice_count: brand-new or rarely-seen vendors carry more risk
    than an established, frequently-paid one.
  - log_amount: raw scale, log-transformed so the forest isn't dominated by
    a few high-dollar vendors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "amount_zscore_vs_vendor",
    "is_round_number",
    "submission_lag_days",
    "days_since_vendor_last_invoice",
    "vendor_invoice_count",
    "log_amount",
]


def _is_round(amount: float) -> int:
    """True if the amount is a "too clean" round number.

    Round to the nearest cent first to avoid floating-point artifacts
    (e.g. 4999.999999999) being treated as non-round.
    """
    cents = round(amount * 100)
    return int(cents % 5000 == 0)  # round to nearest $50


def build_anomaly_features(
    df: pd.DataFrame,
    vendor_col: str = "vendor_name",
    amount_col: str = "amount",
    invoice_date_col: str = "invoice_date",
    submission_date_col: str = "submission_date",
) -> pd.DataFrame:
    """Compute per-invoice engineered features for anomaly scoring.

    Vendor statistics (mean/std/count) are computed leave-one-out-free —
    i.e. from the *whole* vendor history including the row itself. This
    mirrors how a real AP system would actually run this check: scoring a
    batch of invoices against the vendor's established historical pattern,
    not a strict train/test split (there is no "future" to leak from here,
    unlike the forecasting-style problems where walk-forward validation
    matters).
    """
    out = df.copy().sort_values(invoice_date_col).reset_index(drop=True)

    vendor_stats = out.groupby(vendor_col)[amount_col].agg(["mean", "std", "count"])
    vendor_stats["std"] = vendor_stats["std"].fillna(vendor_stats["mean"].abs() * 0.1 + 1.0)
    vendor_stats.loc[vendor_stats["std"] == 0, "std"] = 1.0

    out = out.merge(
        vendor_stats.rename(columns={"mean": "_vendor_mean", "std": "_vendor_std", "count": "vendor_invoice_count"}),
        left_on=vendor_col,
        right_index=True,
        how="left",
    )
    out["amount_zscore_vs_vendor"] = (out[amount_col] - out["_vendor_mean"]) / out["_vendor_std"]
    out["is_round_number"] = out[amount_col].apply(_is_round)
    out["log_amount"] = np.log1p(out[amount_col].clip(lower=0))

    if submission_date_col in out.columns:
        out["submission_lag_days"] = (out[submission_date_col] - out[invoice_date_col]).dt.days
    else:
        out["submission_lag_days"] = 0

    out["days_since_vendor_last_invoice"] = (
        out.groupby(vendor_col)[invoice_date_col].diff().dt.days.fillna(999)
    )

    out = out.drop(columns=["_vendor_mean", "_vendor_std"])
    return out


@dataclass
class AnomalyDetectorConfig:
    contamination: float = 0.08  # rough prior on fraction of invoices worth review
    n_estimators: int = 200
    random_state: int = 42


def score_anomalies(features: pd.DataFrame, config: AnomalyDetectorConfig | None = None) -> pd.DataFrame:
    """Fit an Isolation Forest on the engineered features and attach an
    anomaly score in [0, 1] (higher = more anomalous) to each row, plus the
    single most-deviant feature as a human-readable reason.
    """
    cfg = config or AnomalyDetectorConfig()
    X = features[FEATURE_COLUMNS].fillna(0).to_numpy()

    model = IsolationForest(
        contamination=cfg.contamination,
        n_estimators=cfg.n_estimators,
        random_state=cfg.random_state,
    )
    model.fit(X)

    # decision_function: higher = more normal. Flip and min-max scale to
    # [0, 1] so it combines cleanly with the duplicate-detection score.
    raw = -model.decision_function(X)
    span = raw.max() - raw.min()
    anomaly_score = (raw - raw.min()) / span if span > 1e-9 else np.zeros_like(raw)

    out = features.copy()
    out["anomaly_score"] = anomaly_score
    out["anomaly_reason"] = _explain_rows(features)
    return out


def _explain_rows(features: pd.DataFrame) -> list[str]:
    """Cheap, interpretable "why" independent of the forest's internal
    split structure: report whichever engineered feature is most unusual
    relative to the rest of the dataset for that row.

    This is deliberately simple (z-score of each feature across the whole
    batch) rather than a proper SHAP-style attribution, because the point
    is a fast, honest explanation a reviewer can sanity-check in a glance,
    not a precise decomposition of the forest's decision boundary.
    """
    reasons = []
    zscores = {}
    for col in FEATURE_COLUMNS:
        vals = features[col].fillna(0)
        std = vals.std()
        zscores[col] = (vals - vals.mean()) / std if std > 1e-9 else pd.Series(0, index=vals.index)

    label_map = {
        "amount_zscore_vs_vendor": lambda z, r: f"amount is {abs(r['amount_zscore_vs_vendor']):.1f} std devs from vendor's typical amount",
        "is_round_number": lambda z, r: "suspiciously round amount",
        "submission_lag_days": lambda z, r: f"unusual submission timing ({r['submission_lag_days']:.0f} day lag)",
        "days_since_vendor_last_invoice": lambda z, r: "invoiced unusually soon after this vendor's last invoice",
        "vendor_invoice_count": lambda z, r: "vendor with very few historical invoices",
        "log_amount": lambda z, r: "unusually large invoice amount",
    }

    for idx, row in features.iterrows():
        col_z = {col: abs(zscores[col].loc[idx]) for col in FEATURE_COLUMNS}
        top_col = max(col_z, key=col_z.get)
        reasons.append(label_map[top_col](col_z[top_col], row))
    return reasons

"""Combined risk scoring, ranked review queue, and detection evaluation.

An AP reviewer doesn't want two separate lists (one of near-duplicates, one
of statistical outliers) — they want a single prioritized queue. This module
combines the duplicate-likelihood score (src/duplicates.py) and the anomaly
score (src/anomaly.py) into one risk score per invoice, ranks the review
queue by it, and attaches a `why` string built from whichever signal(s)
actually fired — a reviewer should never have to trust a black-box number
without a reason.

Because the synthetic data plants known fraud/duplicate invoices with
ground-truth labels, `evaluate` can report real precision@k and recall
instead of asserting the pipeline "seems to work." On real (unlabeled) data
these evaluation functions simply aren't called — the ranked queue is the
whole deliverable there.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_review_queue(
    invoices: pd.DataFrame,
    anomaly_scored: pd.DataFrame,
    duplicate_scores: pd.DataFrame,
    id_col: str = "invoice_id",
    duplicate_weight: float = 0.6,
    anomaly_weight: float = 0.4,
) -> pd.DataFrame:
    """Merge duplicate + anomaly signals into one ranked risk queue.

    Duplicate evidence is weighted higher by default: a near-duplicate match
    is direct evidence of a specific other invoice, while an anomaly score
    is circumstantial ("this doesn't look like the vendor's usual pattern").
    Both weights are exposed so they can be tuned to an organization's risk
    tolerance.
    """
    merged = invoices[[id_col]].merge(
        anomaly_scored[[id_col, "anomaly_score", "anomaly_reason"]], on=id_col, how="left"
    ).merge(
        duplicate_scores[[id_col, "duplicate_score", "duplicate_match_id", "duplicate_reason"]],
        on=id_col,
        how="left",
    )
    merged["anomaly_score"] = merged["anomaly_score"].fillna(0.0)
    merged["duplicate_score"] = merged["duplicate_score"].fillna(0.0)

    merged["risk_score"] = (
        duplicate_weight * merged["duplicate_score"] + anomaly_weight * merged["anomaly_score"]
    )

    merged["why"] = merged.apply(_build_why, axis=1)

    extra_cols = [c for c in ["vendor_name", "amount", "invoice_date", "description", "label", "fraud_type"] if c in invoices.columns]
    merged = invoices[[id_col] + extra_cols].merge(merged, on=id_col, how="right")

    return merged.sort_values("risk_score", ascending=False).reset_index(drop=True)


def _build_why(row: pd.Series) -> str:
    parts = []
    if row["duplicate_score"] >= 0.72:
        parts.append(f"possible duplicate of {row['duplicate_match_id']} ({row['duplicate_reason']})")
    if row["anomaly_score"] >= 0.6:
        parts.append(f"anomalous: {row['anomaly_reason']}")
    if not parts:
        parts.append("no strong signal")
    return " | ".join(parts)


def precision_at_k(queue: pd.DataFrame, k: int, label_col: str = "label") -> float:
    """Fraction of the top-k ranked invoices that are actually planted fraud.

    This is the metric an AP reviewer cares about directly: "of the invoices
    I actually have time to look at today, how many are worth my time?"
    """
    if label_col not in queue.columns or len(queue) == 0:
        raise ValueError(f"Queue has no '{label_col}' column to evaluate against.")
    top_k = queue.head(k)
    if len(top_k) == 0:
        return 0.0
    return float(top_k[label_col].mean())


def recall_at_k(queue: pd.DataFrame, k: int, label_col: str = "label") -> float:
    """Fraction of ALL planted fraud invoices that were caught in the top-k."""
    if label_col not in queue.columns or len(queue) == 0:
        raise ValueError(f"Queue has no '{label_col}' column to evaluate against.")
    total_positive = queue[label_col].sum()
    if total_positive == 0:
        return float("nan")
    caught = queue.head(k)[label_col].sum()
    return float(caught / total_positive)


def evaluate(queue: pd.DataFrame, ks: tuple = (10, 25, 50, 100), label_col: str = "label") -> pd.DataFrame:
    """Report precision@k / recall@k across several k, plus per-fraud-type
    recall so it's visible which patterns the pipeline is weaker on.
    """
    rows = []
    for k in ks:
        k = min(k, len(queue))
        rows.append(
            {
                "k": k,
                "precision_at_k": round(precision_at_k(queue, k, label_col), 3),
                "recall_at_k": round(recall_at_k(queue, k, label_col), 3),
            }
        )
    return pd.DataFrame(rows)


def evaluate_by_fraud_type(queue: pd.DataFrame, k: int, fraud_type_col: str = "fraud_type", label_col: str = "label") -> pd.DataFrame:
    """Recall at k broken down by fraud pattern, so it's clear e.g. whether
    near-amount duplicates are being caught as reliably as exact duplicates.
    """
    k = min(k, len(queue))
    caught_ids = set(queue.head(k)["invoice_id"])
    planted = queue[queue[label_col] == 1]

    rows = []
    for ftype, group in planted.groupby(fraud_type_col):
        n_total = len(group)
        n_caught = group["invoice_id"].isin(caught_ids).sum()
        rows.append(
            {
                "fraud_type": ftype,
                "n_planted": n_total,
                "n_caught_in_top_k": int(n_caught),
                "recall": round(n_caught / n_total, 3) if n_total else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("fraud_type").reset_index(drop=True)

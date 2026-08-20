"""Synthetic accounts-payable invoice generator with injected fraud/duplicate
patterns and ground-truth labels.

Real AP fraud datasets are not public (companies don't share them), so this
module builds a realistic-looking synthetic ledger: a set of vendors each
with their own "normal" invoicing behavior (typical amount, typical cadence),
then a base population of clean invoices drawn from that behavior, then a
small number of deliberately planted suspicious invoices layered on top.

Because every planted invoice is tagged with its true label and fraud type,
`src/scoring.py` can report real precision/recall numbers instead of just
"looks plausible" — that's what makes the detection claims in the README
checkable rather than asserted.

Fraud/duplicate patterns modeled (each is a real AP-fraud pattern):
  - exact_duplicate: the identical invoice paid twice — the single most
    common source of duplicate-payment loss, usually from re-keying or a
    vendor resubmitting after a slow payment.
  - near_amount_duplicate: a re-submitted invoice with the amount nudged by
    a few dollars/cents specifically to dodge an exact-match dedupe rule.
  - typo_vendor_duplicate: a re-submitted invoice under a slightly altered
    vendor name ("Acme Corp" -> "Acme Crop") to dodge a vendor-exact-match
    dedupe rule — this is why fuzzy/semantic matching is needed at all.
  - round_number_anomaly: a fabricated invoice with a suspiciously round
    amount; genuine invoices almost always carry cents-level noise (taxes,
    unit pricing), so an exact $5,000.00 from a vendor that normally bills
    $4,812.37-style amounts is a classic fabrication tell.
  - out_of_pattern_amount: a real vendor, but an amount far outside that
    vendor's historical range — could be fraud, could be a keying error,
    but either way it's worth a human look.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["invoice_id", "vendor_name", "amount", "invoice_date", "description"]

VENDOR_NAME_POOL = [
    "Acme Corporation", "Northwind Traders", "Globex Industries", "Initech Supply",
    "Umbrella Logistics", "Stark Facilities", "Wayne Maintenance", "Hooli Office Co",
    "Soylent Catering", "Vandelay Industries", "Wonka Packaging", "Cyberdyne Hardware",
    "Massive Dynamic", "Pied Piper Web Services", "Gringotts Payroll Services",
]

DESCRIPTION_TEMPLATES = [
    "Monthly service fee", "Office supplies restock", "Equipment maintenance",
    "Consulting services", "Freight and delivery", "Facility cleaning contract",
    "IT support retainer", "Raw materials shipment", "Catering services",
    "Software license renewal",
]


def _typo_name(name: str, rng: np.random.Generator) -> str:
    """Produce a plausible near-duplicate vendor name (the kind that dodges
    exact-match filters but is obviously the same vendor to a human).
    """
    variants = [
        lambda n: n.replace("Corporation", "Corp"),
        lambda n: n.replace("Corporation", "Crop"),  # letter swap typo
        lambda n: n.replace("Industries", "Indutries"),
        lambda n: n.replace("Services", "Servces"),
        lambda n: n + " LLC",
        lambda n: n.replace(" ", "  "),  # double space
        lambda n: n.lower(),
        lambda n: n[:-1] if n.endswith("s") else n + " Inc",
    ]
    variant = variants[rng.integers(0, len(variants))]
    result = variant(name)
    return result if result != name else name + " Inc"


@dataclass
class AnomalyConfig:
    """Injection rates and magnitudes for each planted pattern.

    Rates are a fraction of the *clean* invoice population; e.g. 0.02 means
    roughly 2 planted invoices per 100 clean ones for that pattern.
    """

    seed: int = 42
    n_vendors: int = 15
    invoices_per_vendor_range: tuple = (25, 60)
    start_date: str = "2023-01-01"
    end_date: str = "2024-12-31"
    submission_lag_days_range: tuple = (0, 10)

    exact_duplicate_rate: float = 0.03
    near_amount_duplicate_rate: float = 0.025
    typo_vendor_duplicate_rate: float = 0.025
    round_number_rate: float = 0.02
    out_of_pattern_rate: float = 0.02


def _generate_clean_invoices(cfg: AnomalyConfig, rng: np.random.Generator) -> pd.DataFrame:
    vendors = rng.choice(VENDOR_NAME_POOL, size=cfg.n_vendors, replace=False)
    start = pd.Timestamp(cfg.start_date)
    end = pd.Timestamp(cfg.end_date)
    span_days = (end - start).days

    rows = []
    invoice_counter = 0
    for vendor in vendors:
        vendor_mean = rng.uniform(300, 8000)
        vendor_std = vendor_mean * rng.uniform(0.05, 0.20)
        n_invoices = rng.integers(*cfg.invoices_per_vendor_range)
        description = DESCRIPTION_TEMPLATES[rng.integers(0, len(DESCRIPTION_TEMPLATES))]

        offsets = np.sort(rng.integers(0, span_days, size=n_invoices))
        for offset in offsets:
            invoice_date = start + timedelta(days=int(offset))
            amount = max(10.0, rng.normal(vendor_mean, vendor_std))
            lag = rng.integers(*cfg.submission_lag_days_range)
            invoice_counter += 1
            rows.append(
                {
                    "invoice_id": f"INV{invoice_counter:06d}",
                    "vendor_name": vendor,
                    "vendor_true_id": vendor,  # ground truth vendor identity
                    "amount": round(float(amount), 2),
                    "invoice_date": invoice_date,
                    "submission_date": invoice_date + timedelta(days=int(lag)),
                    "description": description,
                    "label": 0,
                    "fraud_type": "none",
                    "duplicate_of": None,
                }
            )

    df = pd.DataFrame(rows)
    df.attrs["vendor_stats"] = {
        v: {"mean": g["amount"].mean(), "std": g["amount"].std()}
        for v, g in df.groupby("vendor_name")
    }
    return df


def _inject_fraud(df: pd.DataFrame, cfg: AnomalyConfig, rng: np.random.Generator) -> pd.DataFrame:
    planted_rows = []
    next_id = len(df) + 1

    def new_id():
        nonlocal next_id
        iid = f"INV{next_id:06d}"
        next_id += 1
        return iid

    def sample_sources(rate: float) -> pd.DataFrame:
        n = max(1, int(len(df) * rate))
        idx = rng.choice(df.index, size=min(n, len(df)), replace=False)
        return df.loc[idx]

    # 1. Exact duplicate: identical invoice, resubmitted later, new id.
    for _, src in sample_sources(cfg.exact_duplicate_rate).iterrows():
        resubmit_lag = int(rng.integers(5, 25))
        planted_rows.append(
            {
                "invoice_id": new_id(),
                "vendor_name": src["vendor_name"],
                "vendor_true_id": src["vendor_true_id"],
                "amount": src["amount"],
                "invoice_date": src["invoice_date"],
                "submission_date": src["submission_date"] + timedelta(days=resubmit_lag),
                "description": src["description"],
                "label": 1,
                "fraud_type": "exact_duplicate",
                "duplicate_of": src["invoice_id"],
            }
        )

    # 2. Near-amount duplicate: amount nudged by a few dollars to dodge exact match.
    for _, src in sample_sources(cfg.near_amount_duplicate_rate).iterrows():
        nudge = rng.choice([-1, 1]) * rng.uniform(0.5, 6.0)
        resubmit_lag = int(rng.integers(3, 20))
        planted_rows.append(
            {
                "invoice_id": new_id(),
                "vendor_name": src["vendor_name"],
                "vendor_true_id": src["vendor_true_id"],
                "amount": round(float(src["amount"] + nudge), 2),
                "invoice_date": src["invoice_date"],
                "submission_date": src["submission_date"] + timedelta(days=resubmit_lag),
                "description": src["description"],
                "label": 1,
                "fraud_type": "near_amount_duplicate",
                "duplicate_of": src["invoice_id"],
            }
        )

    # 3. Typo'd vendor name duplicate: same invoice, altered vendor string.
    for _, src in sample_sources(cfg.typo_vendor_duplicate_rate).iterrows():
        resubmit_lag = int(rng.integers(3, 20))
        planted_rows.append(
            {
                "invoice_id": new_id(),
                "vendor_name": _typo_name(src["vendor_name"], rng),
                "vendor_true_id": src["vendor_true_id"],
                "amount": src["amount"],
                "invoice_date": src["invoice_date"],
                "submission_date": src["submission_date"] + timedelta(days=resubmit_lag),
                "description": src["description"],
                "label": 1,
                "fraud_type": "typo_vendor_duplicate",
                "duplicate_of": src["invoice_id"],
            }
        )

    # 4. Round-number anomaly: fabricated invoice, suspiciously round amount.
    for _, src in sample_sources(cfg.round_number_rate).iterrows():
        round_amount = float(rng.integers(2, 20)) * 500.0  # e.g. 1000, 4500, 8500
        planted_rows.append(
            {
                "invoice_id": new_id(),
                "vendor_name": src["vendor_name"],
                "vendor_true_id": src["vendor_true_id"],
                "amount": round_amount,
                "invoice_date": src["invoice_date"] + timedelta(days=int(rng.integers(1, 30))),
                "submission_date": src["submission_date"] + timedelta(days=int(rng.integers(1, 30))),
                "description": src["description"],
                "label": 1,
                "fraud_type": "round_number_anomaly",
                "duplicate_of": None,
            }
        )

    # 5. Out-of-pattern amount: real vendor, amount far outside its normal range.
    vendor_stats = df.attrs.get("vendor_stats", {})
    for _, src in sample_sources(cfg.out_of_pattern_rate).iterrows():
        stats = vendor_stats.get(src["vendor_name"], {"mean": src["amount"], "std": max(src["amount"] * 0.1, 1)})
        direction = rng.choice([-1, 1])
        magnitude = rng.uniform(5, 9)
        outlier_amount = max(10.0, stats["mean"] + direction * magnitude * max(stats["std"], 1))
        planted_rows.append(
            {
                "invoice_id": new_id(),
                "vendor_name": src["vendor_name"],
                "vendor_true_id": src["vendor_true_id"],
                "amount": round(float(outlier_amount), 2),
                "invoice_date": src["invoice_date"] + timedelta(days=int(rng.integers(1, 30))),
                "submission_date": src["submission_date"] + timedelta(days=int(rng.integers(1, 30))),
                "description": src["description"],
                "label": 1,
                "fraud_type": "out_of_pattern_amount",
                "duplicate_of": None,
            }
        )

    planted_df = pd.DataFrame(planted_rows)
    combined = pd.concat([df, planted_df], ignore_index=True)
    return combined.sort_values("invoice_date").reset_index(drop=True)


def generate_invoices(config: AnomalyConfig | None = None) -> pd.DataFrame:
    """Generate a synthetic AP ledger with planted fraud/duplicate invoices.

    Returns a DataFrame with clean invoices (label=0, fraud_type="none")
    plus planted ones (label=1, fraud_type=<pattern>, duplicate_of=<source
    invoice_id> where applicable). `label`/`fraud_type`/`duplicate_of` are
    ground truth for evaluation only — the detection pipeline must not see
    them as features.
    """
    cfg = config or AnomalyConfig()
    rng = np.random.default_rng(cfg.seed)

    clean = _generate_clean_invoices(cfg, rng)
    full = _inject_fraud(clean, cfg, rng)
    full["invoice_date"] = pd.to_datetime(full["invoice_date"])
    full["submission_date"] = pd.to_datetime(full["submission_date"])
    return full.reset_index(drop=True)


def load_invoices(csv_path: str) -> pd.DataFrame:
    """Load a real AP invoice CSV.

    Expected columns: invoice_id, vendor_name, amount, invoice_date,
    description. `submission_date` is optional (defaults to invoice_date).
    No labels are expected/required for real data — the pipeline runs
    unsupervised; labels are a synthetic-data-only evaluation aid.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    if "submission_date" in df.columns:
        df["submission_date"] = pd.to_datetime(df["submission_date"])
    else:
        df["submission_date"] = df["invoice_date"]

    for col, default in [("label", 0), ("fraud_type", "unknown"), ("duplicate_of", None), ("vendor_true_id", None)]:
        if col not in df.columns:
            df[col] = default

    return df.sort_values("invoice_date").reset_index(drop=True)


if __name__ == "__main__":
    invoices = generate_invoices()
    invoices.to_csv("data/synthetic_invoices.csv", index=False)
    n_planted = (invoices["label"] == 1).sum()
    print(f"Wrote {len(invoices)} invoices ({n_planted} planted suspicious) to data/synthetic_invoices.csv")

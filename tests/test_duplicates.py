import pandas as pd

from src.data_gen import AnomalyConfig, generate_invoices
from src.duplicates import DuplicateConfig, aggregate_duplicate_scores, find_near_duplicate_pairs


def _toy_invoice(invoice_id, vendor, amount, date, desc="Monthly service fee"):
    return {
        "invoice_id": invoice_id,
        "vendor_name": vendor,
        "amount": amount,
        "invoice_date": pd.Timestamp(date),
        "description": desc,
    }


def test_exact_duplicate_pair_is_flagged():
    df = pd.DataFrame(
        [
            _toy_invoice("A1", "Acme Corporation", 1000.00, "2024-01-05"),
            _toy_invoice("A2", "Acme Corporation", 1000.00, "2024-01-20"),
        ]
    )
    pairs = find_near_duplicate_pairs(df)
    assert len(pairs) == 1
    assert pairs.iloc[0]["combined_score"] > 0.9


def test_typo_vendor_name_is_flagged_despite_no_exact_match():
    df = pd.DataFrame(
        [
            _toy_invoice("B1", "Acme Corporation", 1250.50, "2024-02-01"),
            _toy_invoice("B2", "Acme Crop", 1250.50, "2024-02-10"),
        ]
    )
    pairs = find_near_duplicate_pairs(df)
    assert len(pairs) == 1
    assert pairs.iloc[0]["combined_score"] >= DuplicateConfig().flag_threshold


def test_near_amount_duplicate_is_flagged():
    df = pd.DataFrame(
        [
            _toy_invoice("C1", "Northwind Traders", 4200.00, "2024-03-01"),
            _toy_invoice("C2", "Northwind Traders", 4203.50, "2024-03-08"),
        ]
    )
    pairs = find_near_duplicate_pairs(df)
    assert len(pairs) == 1


def test_unrelated_invoices_are_not_flagged():
    df = pd.DataFrame(
        [
            _toy_invoice("D1", "Acme Corporation", 1000.00, "2024-01-05", "Monthly service fee"),
            _toy_invoice("D2", "Vandelay Industries", 87.25, "2024-01-06", "Office supplies restock"),
        ]
    )
    pairs = find_near_duplicate_pairs(df)
    assert len(pairs) == 0


def test_identical_invoice_far_apart_in_time_is_not_a_candidate():
    df = pd.DataFrame(
        [
            _toy_invoice("E1", "Acme Corporation", 1000.00, "2023-01-05"),
            _toy_invoice("E2", "Acme Corporation", 1000.00, "2024-06-05"),
        ]
    )
    cfg = DuplicateConfig(max_days_apart=60)
    pairs = find_near_duplicate_pairs(df, config=cfg)
    assert len(pairs) == 0


def test_aggregate_duplicate_scores_covers_every_invoice():
    df = pd.DataFrame(
        [
            _toy_invoice("F1", "Acme Corporation", 1000.00, "2024-01-05"),
            _toy_invoice("F2", "Acme Corporation", 1000.00, "2024-01-10"),
            _toy_invoice("F3", "Vandelay Industries", 55.00, "2024-05-01"),
        ]
    )
    pairs = find_near_duplicate_pairs(df)
    agg = aggregate_duplicate_scores(df, pairs)
    assert set(agg["invoice_id"]) == {"F1", "F2", "F3"}
    assert agg.set_index("invoice_id").loc["F1", "duplicate_score"] > 0
    assert agg.set_index("invoice_id").loc["F3", "duplicate_score"] == 0


def test_planted_duplicate_patterns_are_recalled_at_reasonable_rate():
    """Integration check on the synthetic generator: most planted
    duplicate-style invoices (exact/near-amount/typo-vendor) should surface
    as a candidate pair with *some* invoice, even if not their true source.
    """
    df = generate_invoices(AnomalyConfig(seed=3, n_vendors=10))
    pairs = find_near_duplicate_pairs(df)
    agg = aggregate_duplicate_scores(df, pairs)

    duplicate_types = {"exact_duplicate", "near_amount_duplicate", "typo_vendor_duplicate"}
    planted = df[df["fraud_type"].isin(duplicate_types)]
    flagged_ids = set(agg[agg["duplicate_score"] > 0]["invoice_id"])

    recall = planted["invoice_id"].isin(flagged_ids).mean()
    assert recall >= 0.6

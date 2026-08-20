import pandas as pd

from src.data_gen import AnomalyConfig, generate_invoices


def _make(seed=1, n_vendors=8):
    return generate_invoices(AnomalyConfig(seed=seed, n_vendors=n_vendors))


def test_generates_expected_columns():
    df = _make()
    for col in ["invoice_id", "vendor_name", "amount", "invoice_date", "submission_date", "description", "label", "fraud_type", "duplicate_of"]:
        assert col in df.columns


def test_deterministic_with_seed():
    a = _make(seed=7)
    b = _make(seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_different_seeds_differ():
    a = _make(seed=1)
    b = _make(seed=2)
    assert not a["amount"].equals(b["amount"])


def test_invoice_ids_are_unique():
    df = _make()
    assert df["invoice_id"].is_unique


def test_planted_fraud_is_labeled_and_present():
    df = _make(seed=42, n_vendors=15)
    planted = df[df["label"] == 1]
    assert len(planted) > 0
    expected_types = {
        "exact_duplicate",
        "near_amount_duplicate",
        "typo_vendor_duplicate",
        "round_number_anomaly",
        "out_of_pattern_amount",
    }
    assert set(planted["fraud_type"].unique()) <= expected_types
    assert set(planted["fraud_type"].unique()) == expected_types  # all 5 patterns present at default rates


def test_clean_invoices_have_no_fraud_type():
    df = _make()
    clean = df[df["label"] == 0]
    assert (clean["fraud_type"] == "none").all()
    assert clean["duplicate_of"].isna().all()


def test_duplicate_pairs_reference_a_real_source_invoice():
    df = _make(seed=42, n_vendors=15)
    dup_rows = df[df["duplicate_of"].notna()]
    valid_ids = set(df["invoice_id"])
    assert len(dup_rows) > 0
    assert dup_rows["duplicate_of"].isin(valid_ids).all()


def test_exact_duplicate_amounts_match_source():
    df = _make(seed=42, n_vendors=15)
    exact = df[df["fraud_type"] == "exact_duplicate"]
    lookup = df.set_index("invoice_id")["amount"]
    for _, row in exact.iterrows():
        assert row["amount"] == lookup[row["duplicate_of"]]


def test_amounts_are_positive():
    df = _make()
    assert (df["amount"] > 0).all()

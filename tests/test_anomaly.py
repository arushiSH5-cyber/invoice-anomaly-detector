import pandas as pd

from src.anomaly import build_anomaly_features, score_anomalies
from src.data_gen import AnomalyConfig, generate_invoices


def test_build_anomaly_features_has_expected_columns():
    df = generate_invoices(AnomalyConfig(seed=1, n_vendors=6))
    feats = build_anomaly_features(df)
    for col in [
        "amount_zscore_vs_vendor", "is_round_number", "submission_lag_days",
        "days_since_vendor_last_invoice", "vendor_invoice_count", "log_amount",
    ]:
        assert col in feats.columns


def test_zscore_is_vendor_specific_not_global():
    df = pd.DataFrame(
        {
            "invoice_id": ["A1", "A2", "A3", "B1", "B2", "B3"],
            "vendor_name": ["Small Vendor"] * 3 + ["Big Vendor"] * 3,
            "amount": [100.0, 105.0, 95.0, 8000.0, 8100.0, 7900.0],
            "invoice_date": pd.to_datetime(
                ["2024-01-01", "2024-02-01", "2024-03-01", "2024-01-01", "2024-02-01", "2024-03-01"]
            ),
            "submission_date": pd.to_datetime(
                ["2024-01-02", "2024-02-02", "2024-03-02", "2024-01-02", "2024-02-02", "2024-03-02"]
            ),
            "description": ["fee"] * 6,
        }
    )
    feats = build_anomaly_features(df)
    # Small Vendor's amounts should score near-zero z against ITS OWN mean,
    # not be dragged toward Big Vendor's much larger scale.
    small_vendor_z = feats[feats["vendor_name"] == "Small Vendor"]["amount_zscore_vs_vendor"]
    assert (small_vendor_z.abs() < 2).all()


def test_round_number_flagged():
    df = pd.DataFrame(
        {
            "invoice_id": ["A1", "A2"],
            "vendor_name": ["Acme", "Acme"],
            "amount": [5000.00, 4832.17],
            "invoice_date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "submission_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "description": ["fee", "fee"],
        }
    )
    feats = build_anomaly_features(df)
    round_row = feats[feats["invoice_id"] == "A1"].iloc[0]
    noisy_row = feats[feats["invoice_id"] == "A2"].iloc[0]
    assert round_row["is_round_number"] == 1
    assert noisy_row["is_round_number"] == 0


def test_planted_anomalies_score_higher_than_clean_invoices():
    df = generate_invoices(AnomalyConfig(seed=5, n_vendors=12))
    feats = build_anomaly_features(df)
    scored = score_anomalies(feats)

    anomaly_types = {"round_number_anomaly", "out_of_pattern_amount"}
    planted_score = scored[scored["fraud_type"].isin(anomaly_types)]["anomaly_score"].mean()
    clean_score = scored[scored["fraud_type"] == "none"]["anomaly_score"].mean()

    assert planted_score > clean_score


def test_anomaly_score_bounded_zero_to_one():
    df = generate_invoices(AnomalyConfig(seed=2, n_vendors=6))
    feats = build_anomaly_features(df)
    scored = score_anomalies(feats)
    assert scored["anomaly_score"].between(0, 1).all()


def test_every_row_has_a_reason_string():
    df = generate_invoices(AnomalyConfig(seed=2, n_vendors=6))
    feats = build_anomaly_features(df)
    scored = score_anomalies(feats)
    assert scored["anomaly_reason"].notna().all()
    assert (scored["anomaly_reason"].str.len() > 0).all()

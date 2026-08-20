import pandas as pd

from src.anomaly import build_anomaly_features, score_anomalies
from src.data_gen import AnomalyConfig, generate_invoices
from src.duplicates import aggregate_duplicate_scores, find_near_duplicate_pairs
from src.scoring import build_review_queue, evaluate, precision_at_k, recall_at_k


def test_precision_at_k_basic():
    queue = pd.DataFrame({"invoice_id": list("ABCDE"), "label": [1, 1, 0, 0, 1]})
    assert precision_at_k(queue, 2) == 1.0
    assert precision_at_k(queue, 5) == 3 / 5


def test_recall_at_k_basic():
    queue = pd.DataFrame({"invoice_id": list("ABCDE"), "label": [1, 1, 0, 0, 1]})
    assert recall_at_k(queue, 2) == 2 / 3
    assert recall_at_k(queue, 5) == 1.0


def test_evaluate_returns_one_row_per_k():
    queue = pd.DataFrame({"invoice_id": list("ABCDE"), "label": [1, 0, 1, 0, 1]})
    result = evaluate(queue, ks=(1, 3, 5))
    assert list(result["k"]) == [1, 3, 5]
    assert "precision_at_k" in result.columns
    assert "recall_at_k" in result.columns


def _run_pipeline(seed=9, n_vendors=12):
    invoices = generate_invoices(AnomalyConfig(seed=seed, n_vendors=n_vendors))
    pairs = find_near_duplicate_pairs(invoices)
    dup_scores = aggregate_duplicate_scores(invoices, pairs)
    feats = build_anomaly_features(invoices)
    anomaly_scored = score_anomalies(feats)
    queue = build_review_queue(invoices, anomaly_scored, dup_scores)
    return invoices, queue


def test_review_queue_beats_random_baseline_at_top_k():
    """The core credibility claim of this project: the ranked queue should
    surface planted fraud far more often than chance would in the same
    top-k slice.
    """
    invoices, queue = _run_pipeline()
    k = 50
    base_rate = invoices["label"].mean()
    p_at_k = precision_at_k(queue, k)
    assert p_at_k > base_rate * 2


def test_review_queue_is_sorted_descending_by_risk_score():
    _, queue = _run_pipeline()
    scores = queue["risk_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_flagged_invoices_have_a_non_trivial_why():
    _, queue = _run_pipeline()
    top = queue.head(20)
    assert (top["why"] != "no strong signal").mean() > 0.5


def test_every_invoice_appears_exactly_once_in_queue():
    invoices, queue = _run_pipeline()
    assert len(queue) == len(invoices)
    assert queue["invoice_id"].is_unique

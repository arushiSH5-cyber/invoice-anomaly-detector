"""Near-duplicate invoice detection: fuzzy string matching + semantic
embeddings + amount/date proximity.

Why not just exact-match on (vendor, amount, date)? Because that's exactly
what duplicate-payment fraud is built to dodge: a vendor name typo'd by one
letter, or an amount nudged by a few dollars, sails straight through an
exact-match dedupe rule. Two independent text signals are combined instead:

  - fuzzy string similarity (rapidfuzz) on the vendor name catches character-
    level edits: "Acme Corp" vs "Acme Crop" vs "Acme  Corp" (double space).
  - semantic embedding similarity (sentence-transformers) on vendor +
    description catches meaning-level closeness that character edits miss,
    e.g. abbreviations or reordered words, and is robust to the fuzzy score
    being dragged down by a single transposed letter in a short string.

Neither signal alone is reliable (fuzzy match is blind to synonyms; semantic
similarity can rate two *different* short vendor names as deceptively
similar), so both are combined with amount and date proximity: a real
duplicate submission is close in time and near-identical in amount, not just
textually similar.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_embedder():
    """Lazily load the sentence-transformer model once per process.

    Cached because loading it is the expensive part (model weights), while
    encoding a batch of invoice strings is cheap by comparison.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(_EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode a list of strings to L2-normalized embeddings (so dot product
    == cosine similarity downstream).
    """
    model = _get_embedder()
    embeddings = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(embeddings)


@dataclass
class DuplicateConfig:
    max_days_apart: int = 60
    fuzzy_weight: float = 0.35
    semantic_weight: float = 0.35
    amount_weight: float = 0.20
    date_weight: float = 0.10
    text_gate: float = 0.55  # min(fuzzy, semantic-ish) needed before a pair is even scored
    flag_threshold: float = 0.72


def _amount_closeness(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1.0)
    return max(0.0, 1.0 - abs(a - b) / denom)


def _date_closeness(days_apart: float, max_days_apart: int) -> float:
    return max(0.0, 1.0 - days_apart / max_days_apart)


def find_near_duplicate_pairs(
    df: pd.DataFrame,
    config: DuplicateConfig | None = None,
    id_col: str = "invoice_id",
    vendor_col: str = "vendor_name",
    amount_col: str = "amount",
    date_col: str = "invoice_date",
    desc_col: str = "description",
) -> pd.DataFrame:
    """Find candidate near-duplicate invoice pairs.

    Candidate generation ("blocking") first restricts to pairs within
    `max_days_apart` — two invoices six months apart are never a duplicate
    resubmission regardless of text similarity, and skipping them keeps the
    (more expensive) text scoring step from scaling quadratically with the
    whole dataset.

    Returns one row per flagged pair with the individual signal scores, the
    combined score, and a human-readable `reason` string.
    """
    cfg = config or DuplicateConfig()
    n = len(df)
    if n < 2:
        return _empty_pairs_frame()

    df = df.reset_index(drop=True)
    dates = df[date_col].values.astype("datetime64[D]").astype(np.int64)
    amounts = df[amount_col].to_numpy(dtype=float)
    vendor_names = df[vendor_col].astype(str).tolist()
    descriptions = df[desc_col].astype(str).tolist() if desc_col in df.columns else [""] * n
    ids = df[id_col].tolist()

    date_diff = np.abs(dates[:, None] - dates[None, :])
    i_idx, j_idx = np.where(np.triu(date_diff <= cfg.max_days_apart, k=1))
    if len(i_idx) == 0:
        return _empty_pairs_frame()

    combined_text = [f"{v} {d}" for v, d in zip(vendor_names, descriptions)]
    embeddings = embed_texts(combined_text)

    rows = []
    for i, j in zip(i_idx, j_idx):
        fuzzy_score = fuzz.token_sort_ratio(vendor_names[i], vendor_names[j]) / 100.0
        semantic_score = float(np.dot(embeddings[i], embeddings[j]))
        semantic_score = max(0.0, min(1.0, semantic_score))

        text_signal = max(fuzzy_score, semantic_score)
        if text_signal < cfg.text_gate:
            continue

        amt_close = _amount_closeness(amounts[i], amounts[j])
        days_apart = float(date_diff[i, j])
        date_close = _date_closeness(days_apart, cfg.max_days_apart)

        combined = (
            cfg.fuzzy_weight * fuzzy_score
            + cfg.semantic_weight * semantic_score
            + cfg.amount_weight * amt_close
            + cfg.date_weight * date_close
        )
        if combined < cfg.flag_threshold:
            continue

        reasons = []
        if fuzzy_score >= 0.85:
            reasons.append(f"vendor name {fuzzy_score:.0%} fuzzy match")
        if semantic_score >= 0.85:
            reasons.append(f"semantic similarity {semantic_score:.0%}")
        if amt_close >= 0.98:
            reasons.append("near-identical amount")
        elif amt_close >= 0.9:
            reasons.append(f"amount within ${abs(amounts[i] - amounts[j]):.2f}")
        if days_apart <= 30:
            reasons.append(f"{int(days_apart)} days apart")
        reason = "; ".join(reasons) if reasons else "combined text/amount/date similarity"

        rows.append(
            {
                "invoice_id_a": ids[i],
                "invoice_id_b": ids[j],
                "fuzzy_score": round(fuzzy_score, 4),
                "semantic_score": round(semantic_score, 4),
                "amount_closeness": round(amt_close, 4),
                "date_closeness": round(date_close, 4),
                "days_apart": int(days_apart),
                "combined_score": round(combined, 4),
                "reason": reason,
            }
        )

    if not rows:
        return _empty_pairs_frame()

    return pd.DataFrame(rows).sort_values("combined_score", ascending=False).reset_index(drop=True)


def _empty_pairs_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "invoice_id_a", "invoice_id_b", "fuzzy_score", "semantic_score",
            "amount_closeness", "date_closeness", "days_apart", "combined_score", "reason",
        ]
    )


def aggregate_duplicate_scores(df: pd.DataFrame, pairs: pd.DataFrame, id_col: str = "invoice_id") -> pd.DataFrame:
    """Collapse pairwise duplicate scores to one row per invoice: the
    strongest duplicate signal that invoice is involved in, plus why.

    An invoice can appear in multiple flagged pairs (e.g. it's the original
    *and* has both a near-amount and a typo'd-vendor resubmission); we keep
    the single highest-scoring match since that's the one most worth a
    reviewer's attention.
    """
    best = {iid: {"duplicate_score": 0.0, "duplicate_match_id": None, "duplicate_reason": None} for iid in df[id_col]}

    for _, row in pairs.iterrows():
        for this_id, other_id in [(row["invoice_id_a"], row["invoice_id_b"]), (row["invoice_id_b"], row["invoice_id_a"])]:
            if this_id not in best:
                continue
            if row["combined_score"] > best[this_id]["duplicate_score"]:
                best[this_id] = {
                    "duplicate_score": row["combined_score"],
                    "duplicate_match_id": other_id,
                    "duplicate_reason": row["reason"],
                }

    out = pd.DataFrame.from_dict(best, orient="index").rename_axis(id_col).reset_index()
    return out

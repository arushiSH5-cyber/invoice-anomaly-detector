# Invoice Anomaly Detector

Catches duplicate and suspicious invoices in accounts-payable (AP) data —
the kind that exact-match dedupe rules miss because they're specifically
altered to dodge them.

## The problem

Companies lose billions of dollars a year to duplicate payments and invoice
fraud. The costly cases are rarely identical re-submissions — those get
caught by a basic exact-match check. The costly cases are near-misses:

- the same invoice paid twice under a **slightly different vendor name**
  ("Acme Corp" vs "Acme Crop")
- the same invoice resubmitted with the **amount nudged by a few dollars**
  specifically to dodge an exact-match filter
- a **fabricated invoice** with a suspiciously round amount, from a vendor
  that normally bills messier, cents-level numbers
- a real vendor, but an amount **far outside** that vendor's historical range

This project builds a detection pipeline for exactly those patterns, using
fuzzy text matching, semantic embeddings, and statistical anomaly detection
— combined into one ranked "review this" queue with a stated reason for
every flag.

## How it works

```
src/data_gen.py   synthetic AP ledger + 5 planted fraud/duplicate patterns, with labels
src/duplicates.py fuzzy (rapidfuzz) + semantic (sentence-transformers) near-duplicate matching
src/anomaly.py    Isolation Forest over engineered per-invoice features
src/scoring.py    combined risk score, ranked queue, precision@k / recall@k evaluation
app.py            Streamlit dashboard
```

1. **Data.** `src/data_gen.py` simulates a set of vendors, each with its own
   normal invoicing behavior (typical amount, typical cadence), generates a
   clean invoice population from that behavior, then plants a small number
   of labeled suspicious invoices on top (see patterns above). A real CSV
   can be loaded instead via `load_invoices()` — same downstream pipeline,
   just without ground-truth labels to evaluate against.

2. **Near-duplicate detection.** For every invoice pair within a 60-day
   window, `src/duplicates.py` combines a fuzzy string score
   (`rapidfuzz.fuzz.token_sort_ratio` on vendor name) with a semantic
   embedding similarity (`sentence-transformers/all-MiniLM-L6-v2` on
   vendor + description), plus amount and date closeness, into one
   combined score. Pairs above threshold are flagged with a human-readable
   reason ("vendor name 92% fuzzy match; near-identical amount; 8 days
   apart").

3. **Anomaly detection.** `src/anomaly.py` engineers features that profile
   each vendor's own historical pattern — amount z-score *against that
   vendor's own mean*, round-number flag, submission-timing lag, days since
   the vendor's last invoice, vendor invoice frequency — and fits an
   Isolation Forest over them. Each score comes with an explanation: the
   single engineered feature furthest from the dataset's typical value for
   that row.

4. **Scoring.** `src/scoring.py` combines duplicate-likelihood and anomaly
   scores into one risk score (duplicate evidence weighted higher, since
   it points at a specific other invoice rather than being circumstantial),
   ranks the full invoice set by it, and — because the synthetic data
   carries planted labels — reports precision@k / recall@k so detection
   quality is a checkable number, not a claim.

## Detection performance

Measured on the default synthetic dataset (`AnomalyConfig(seed=42,
n_vendors=15)` — 791 invoices, 83 planted suspicious, ~10.5% base rate):

| k   | precision@k | recall@k |
|-----|-------------|----------|
| 10  | 1.00        | 0.12     |
| 25  | 0.92        | 0.28     |
| 50  | 0.70        | 0.42     |
| 100 | 0.65        | 0.78     |

At k=10, every single flagged invoice was genuinely planted fraud. At
k=100 (about 13% of the dataset), the queue catches 78% of all planted
fraud — a reviewer working through the top eighth of invoices catches
most of the problem, instead of spot-checking at random.

Recall by fraud pattern, within the top 100:

| fraud pattern            | planted | caught | recall |
|---------------------------|---------|--------|--------|
| typo_vendor_duplicate      | 17      | 17     | 1.00   |
| round_number_anomaly       | 14      | 14     | 1.00   |
| out_of_pattern_amount      | 14      | 11     | 0.79   |
| exact_duplicate            | 21      | 15     | 0.71   |
| near_amount_duplicate      | 17      | 8      | 0.47   |

**Why the split looks like this:** typo'd vendor names and round-number
fabrications are the easiest catches — they're exactly what fuzzy/semantic
matching and the round-number feature are built for, so recall is
essentially perfect. Near-amount duplicates are the hardest: a $3.50 nudge
on a $4,000+ invoice barely moves the amount-closeness signal, and the
vendor name and description are identical, so the pair still scores high
*text*-similarity but sometimes falls just under the combined threshold
against a closer-matching decoy pair elsewhere in the same vendor's
history. Loosening `DuplicateConfig.flag_threshold` recovers more of these
at the cost of more false positives lower in the queue — a real deployment
would tune this against an organization's actual reviewer capacity.

Re-run this table yourself:

```bash
python -c "
from src.data_gen import AnomalyConfig, generate_invoices
from src.duplicates import find_near_duplicate_pairs, aggregate_duplicate_scores
from src.anomaly import build_anomaly_features, score_anomalies
from src.scoring import build_review_queue, evaluate, evaluate_by_fraud_type

inv = generate_invoices(AnomalyConfig(seed=42, n_vendors=15))
pairs = find_near_duplicate_pairs(inv)
dup = aggregate_duplicate_scores(inv, pairs)
feats = build_anomaly_features(inv)
anom = score_anomalies(feats)
queue = build_review_queue(inv, anom, dup)

print(evaluate(queue, ks=(10, 25, 50, 100)))
print(evaluate_by_fraud_type(queue, k=100))
"
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` sentence-transformer weights
(~90MB) from Hugging Face; subsequent runs use the local cache.

## Run the dashboard

```bash
streamlit run app.py
```

Generate a synthetic dataset or upload your own CSV
(columns: `invoice_id, vendor_name, amount, invoice_date, description`,
optionally `submission_date`), tune the duplicate-window / threshold /
anomaly-rate sliders, and review the ranked queue with each invoice's
flag reason.

## Run the tests

```bash
pytest tests/ -v
```

Coverage includes: planted duplicate patterns are actually caught as
candidate pairs, vendor-specific (not global) amount z-scoring, planted
anomalies score higher than clean invoices, the combined risk queue beats
a random baseline at top-k, and every invoice appears exactly once in the
output queue.

## Design notes / trade-offs

- **Isolation Forest over an autoencoder.** With a few hundred to a few
  thousand invoices and under a dozen engineered features, a forest needs
  no architecture tuning, trains in milliseconds, and — critically — its
  inputs are inspectable, which is what makes the per-row "why" honest
  rather than a black box.
- **Date-window blocking before text scoring.** Comparing every invoice
  pair in a multi-year ledger is wasted work — a duplicate resubmission is
  by definition close in time. Restricting candidate pairs to a 60-day
  window (configurable) keeps duplicate detection fast without weakening
  it, since nothing outside that window would be flagged anyway.
- **Duplicate score weighted above anomaly score in the combined risk
  score** (0.6 / 0.4 by default). A duplicate match points at a specific
  other invoice as evidence; an anomaly score is circumstantial. Both
  weights are exposed as parameters.

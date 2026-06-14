# Expert-Learning Organizational Reasoning Engine

An AI system that answers operational/engineering questions over a company's scattered
knowledge (Slack, issue tracker, wiki, code) — and **learns from expert corrections so it
reasons better on future questions**, not just searches harder.

When an expert corrects an answer, the system extracts the *reusable reasoning strategy* the
expert used (not the raw facts) and applies it to later, unseen questions of the same type.
This is demonstrated with a train/test split: strategies learned from training questions
measurably improve answers to **held-out** questions whose ground truth was never used for
learning.

---

## Architecture

```
                 ┌──────────────────────────────────────────────┐
                 │              Streamlit UI (app.py)            │
                 │   Investigate · Transfer Demo · Dashboard     │
                 └───────────────────────┬──────────────────────┘
                                         │
   LAYER 1 — RETRIEVAL          LAYER 2 — LEARNING            LAYER 3 — EVALUATION
   hybrid (vector+BM25+RRF)     gap analysis →                evidence coverage (retr vs use)
   + bounded agentic loop       abstracted strategies →       multi-judge similarity + root cause
   (retriever.py)               LLM novelty gate →            grounded confidence + ECE
                                semantic store + exemplars     (evaluation.py, confidence.py)
                                (gap_analyzer, learning_store,
                                 classifier)
                                         │
                       ┌─────────────────┴─────────────────┐
                       │  ChromaDB (vectors) · BM25 (kw)    │
                       │  SQLite: corrections · strategies  │
                       │          · investigation_metrics   │
                       └───────────────────────────────────┘
                              Groq · llama-3.1-8b-instant (llm.py)
```

- **V1 (baseline):** hybrid retrieval → answer. No learned strategies (a stable baseline).
- **V2 (learned):** classify question type → fetch learned strategies + nearest past correction
  → strategy-guided agentic retrieval → answer. No expert is needed at inference; strategies
  come from *past* corrections of the same type.
- **Novelty gate:** new strategies are added only if an LLM judges them to add something not
  already in the library — so the store stays lean and doesn't accumulate paraphrases.

---

## Setup

Requires **Python 3.12** (3.13/3.14 lack prebuilt wheels for some deps).

```bash
cd "intern project"
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt

# Groq API key (free): https://console.groq.com  → API Keys
cp .env.example .env
#   then edit .env:
#   GROQ_API_KEY=gsk_...
#   MODEL=llama-3.1-8b-instant
```

> **Groq free-tier limits (8B):** ~6,000 tokens/**minute** and 14,400 requests/**day**. There is
> no daily *token* ceiling, so bulk runs are never blocked — they just throttle to ~6k tok/min.
> The client uses `max_retries=0` and handles backoff itself so latency is measured correctly.

---

## Run

```bash
# 1. Build the vector index (one-time; rebuilds on data change)
venv/bin/python -c "from src.indexer import build_index; build_index(force=True)"

# 2. Launch the app
venv/bin/streamlit run app.py
#    Investigate   -> full loop on the TRAINING questions (V1 -> expert -> gap -> learn -> V2),
#                     records per-investigation metrics
#    Transfer Demo -> a HELD-OUT question answered V1 vs V2 using the learned library (read-only)
#    Dashboard     -> strategy library + two metric sections (Investigations / Held-out)

# 3. Populate the dashboard from scratch (wipes DB, builds strategies, scores both splits)
venv/bin/python run_all.py

# 4. Re-sample only the held-out questions against the existing strategies (no wipe/retrain)
venv/bin/python run_test.py

# (optional) extended metrics: faithfulness + confidence calibration (ECE) -> results/eval_results.json
venv/bin/python experiment.py
```

---

## Project structure

```
data/                 synthetic knowledge base + questions
  slack_threads, issues, wiki_docs, repo_data ....... knowledge sources (27 docs)
  questions / expert_answers ........................ training set (build strategies)
  test_questions / test_expert_answers .............. held-out set (measure transfer)
  test_scenarios.json, gold_sources.json ............ eval manifest + gold evidence sets
src/
  indexer.py        load + chunk + embed -> ChromaDB; shared load_all_chunks()
  embeddings.py     shared sentence-transformer model + cosine
  retriever.py      vector + BM25 + RRF fusion; bounded agentic retrieval
  classifier.py     question-type classifier (shared taxonomy)
  answerer.py       answer_v1 (baseline) / answer_v2 (learned)
  gap_analyzer.py   expert-vs-AI gap -> abstracted reusable strategies
  learning_store.py SQLite: corrections, strategies (LLM novelty gate), investigation_metrics
  evaluation.py     evidence coverage, faithfulness, similarity + root-cause judge
  confidence.py     grounded confidence, self-consistency, ECE
  llm.py            Groq client (single 8B model); tracked rate-limit backoff
app.py              Streamlit UI (3 pages)
run_all.py          full population pass (training + held-out) -> DB
run_test.py         re-run held-out only against existing strategies
experiment.py       extended eval harness (faithfulness, ECE) -> results/eval_results.json
PLAN.md             build plan + phase status
ONEPAGER.md         architecture, assumptions, results, what's next
```

---

## Key design decisions

- **Learning = abstracted strategies, not fact injection.** Storing "Jordan skipped DBA review
  on PR #89" only patches one question. We store *"for release delays, check whether a mandatory
  cross-team approval was skipped and why"* — which transfers to new questions of that type.
- **Hybrid retrieval.** Pure vector search misses documents semantically dissimilar to the
  question (a "release delay" answered by a ticket that reads like a "DB migration bug"). BM25
  catches exact identifiers (`v2.3.1`); RRF fuses the two rankings.
- **Novelty-gated strategy store.** An LLM decides which candidate strategies are genuinely new,
  keeping the library lean (~3 per type) instead of accumulating paraphrases.
- **Grounded confidence.** The model's self-reported confidence is overconfident; we ground it in
  evidence coverage + faithfulness and floor it on abstention — better calibrated (lower ECE).
- **Train/test split.** Transfer is measured on held-out questions whose ground truth never
  builds strategies — so improvement reflects generalization, not memorization.

See **ONEPAGER.md** for results and analysis.

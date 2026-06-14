# Expert-Learning Organizational Reasoning Engine — One-Pager

## Problem
Teams keep knowledge in Slack, issue trackers, wikis, and code — yet people still depend on a
few experts for "why was the release delayed?", "what caused the incident?", "what's blocking the
milestone?". Search tools retrieve facts but miss root cause, causal chains, and the investigative
*method* an expert applies. **Goal:** an AI that learns how experts reason and measurably improves
over feedback cycles.

## Approach (three layers)
1. **Retrieval** — hybrid dense (ChromaDB) + sparse (BM25) with Reciprocal Rank Fusion, plus a
   bounded agentic loop that decomposes a question into sub-queries. Fixes the core failure of
   pure vector RAG: documents that *answer* a question but don't *read like* it (a release delay
   explained by a ticket that looks like a DB-migration bug).
2. **Learning** — when an expert corrects an answer, a gap analysis extracts **abstracted,
   org-specific reasoning strategies** (not raw facts). An **LLM novelty gate** adds only strategies
   not already in the library (keeping it lean, ~3 per type). At inference a new question is
   classified, its type's strategies + the nearest past correction guide *what to search for* and
   *how to reason*. No expert is present at inference.
3. **Evaluation** — custom RAGAS-style metrics: evidence coverage (retrieval vs. usage),
   similarity + root-cause judges, faithfulness, and **evidence-grounded confidence** with ECE.

## Why this is *learning*, not patching
Transfer is measured on a **held-out** test set whose ground-truth answers are never used to build
strategies. A strategy learned from one question (payment-service / DBA review) is applied to a
*different* unseen question (auth-service / security review) of the same type — different facts,
same investigative method.

## Results (8B model; spec target in parentheses)
| Metric | Investigations (train, n=5) | Held-out (n=4) | Target |
|---|---|---|---|
| Answer similarity | 0.73 → **0.81** | 0.69 → **0.76** | ≥0.75 |
| Root cause | 0.80 → 0.60 | 0.75 → **0.75** | ≥0.70 |
| Evidence coverage | 0.88 → **0.93** | 0.83 → **0.92** | ≥0.80 |
| Learning improvement | **+16%** | **+12%** | ≥20% |
| Response time (V2) | ~2.0s | ~2.3s | <15s |
| Scenario coverage | 100% | 100% | 100% |

**Clear passes:** evidence coverage (0.83 → 0.92 held-out), response time (~2s), scenario coverage,
held-out root cause. Answer similarity meets target on training and is at the line held-out.

**Honestly-reported gaps (with analysis):**
- **Learning improvement +12–16% (below the 20% target)** — partly a *ceiling effect* (V1 baselines
  are already 0.7–0.95, so there's little headroom), partly model noise. *Individual* questions show
  much more: qt_001 reaches +33% when V1 starts low.
- **High variance on 8B** — both the answerer and the judge are `llama-3.1-8b-instant`, so single-run
  numbers swing. The held-out *absence* question (qt_003) is a coin-flip between a clean abstention
  (scores 1.0) and over-answering (0.0); that one question alone moves the held-out average by
  ~30 points run-to-run. Training root cause dipped to 0.60 on one noisy sample of q_004.
- **Comparison questions** (qt_004) score ~0.4 consistently — a genuine 8B reasoning weakness, not noise.

**The stable, repeatable signals** (consistent across every run): evidence coverage improves
0.83 → 0.92; qt_001 reliably recovers the runbook V1 misses (coverage 0.75 → 1.0); response times ~2s.

## Assumptions & constraints
- Synthetic, anonymized data only (fictional "Velociti Tech", 27 docs). Slack is a JSON feed.
- Human answers are ground truth; reasoning history persisted in SQLite for evaluation.
- LLM: Groq `llama-3.1-8b-instant`. Free tier = ~6k tokens/min, no daily token cap; bulk runs
  throttle but never block.

## What I'd build next
1. **Stabilize the numbers** — average several held-out runs, and/or run answering + judging on a
   larger model (e.g. 70B); single-run 8B metrics are noisy.
2. **Fix the absence case** — when retrieval returns nothing relevant, abstain *without* applying
   strategies, so unanswerable questions don't whipsaw (and strategies don't push over-answering).
3. **Knowledge / evidence graph (LightRAG)** — store entities + typed relations so multi-hop causal
   chains are traversed by edges, not fuzzy similarity.
4. **Online learning loop** — ingest real corrections continuously; re-embed new docs on write.
5. **Strategy consolidation over time** — periodic merge/prune with per-strategy hit-rate tracking.

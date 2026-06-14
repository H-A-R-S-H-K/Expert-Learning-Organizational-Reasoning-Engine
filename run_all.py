"""Full population run for the dashboard.

TRAINING questions -> V1 + gap analysis (novelty-gated strategies) + V2 + metrics (split='training').
HELD-OUT questions -> V1 vs V2 + metrics (split='held-out').

Metrics are upserted by question_id, so re-running replaces rather than duplicates.
Run on the single 8B model. Wipe the DB first for a clean build.
"""
import json
import time
from pathlib import Path

from src.indexer import build_index
from src.answerer import answer_v1, answer_v2
from src.gap_analyzer import analyze_gap
from src.learning_store import record_learning_event, upsert_metrics, get_strategies
from src.evaluation import judge_answer, evidence_coverage
from src.llm import get_client, sleep_elapsed

DATA = Path("data")
load = lambda n: json.load(open(DATA / n))
GOLD = load("gold_sources.json")


def _coverage(qid, chunks):
    c = evidence_coverage([x["source_id"] for x in chunks], [], GOLD.get(qid, []))
    return c["retrieval_coverage"]


def _metrics_row(qid, q, gt, v1, v2, rt, split, client):
    s1, rc1 = judge_answer(q["text"], v1["answer"], gt, client)
    s2, rc2 = judge_answer(q["text"], v2["answer"], gt, client)
    return {
        "question_id": qid, "split": split, "question": q["text"], "question_type": v2["question_type"],
        "v1_similarity": s1, "v2_similarity": s2,
        "v1_root_cause": rc1, "v2_root_cause": rc2,
        "v1_coverage": _coverage(qid, v1["retrieved_chunks"]),
        "v2_coverage": _coverage(qid, v2["retrieved_chunks"]),
        "learning_improvement": round((s2 - s1) / max(s1, 0.01), 3),
        "v2_response_time": rt,
    }


def main():
    import os
    from src.learning_store import DB_PATH
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)  # fresh build each full run (no strategy accumulation)
    build_index()
    client = get_client()

    print("=== TRAINING (build strategies + record metrics) ===")
    questions = {q["id"]: q for q in load("questions.json")}
    experts = {a["question_id"]: a["answer"] for a in load("expert_answers.json")}
    for qid, q in questions.items():
        v1 = answer_v1(q["text"])
        gap = analyze_gap(q["text"], v1["answer"], experts[qid])
        info = record_learning_event(qid, q["text"], gap)
        s0 = sleep_elapsed()
        t0 = time.perf_counter()
        v2 = answer_v2(q["text"])
        rt = round((time.perf_counter() - t0) - (sleep_elapsed() - s0), 2)
        row = _metrics_row(qid, q, experts[qid], v1, v2, rt, "training", client)
        upsert_metrics(row)
        print(f"  {qid} [{gap['question_type']}] +{info['strategies_added']} strat | "
              f"V1 {row['v1_similarity']} -> V2 {row['v2_similarity']} | cov {row['v1_coverage']}->{row['v2_coverage']}")

    print("\n=== HELD-OUT (transfer; ground truth never used for learning) ===")
    tq = {q["id"]: q for q in load("test_questions.json")}
    te = {a["question_id"]: a["answer"] for a in load("test_expert_answers.json")}
    for qid, q in tq.items():
        v1 = answer_v1(q["text"])
        s0 = sleep_elapsed()
        t0 = time.perf_counter()
        v2 = answer_v2(q["text"])
        rt = round((time.perf_counter() - t0) - (sleep_elapsed() - s0), 2)
        row = _metrics_row(qid, q, te[qid], v1, v2, rt, "held-out", client)
        upsert_metrics(row)
        print(f"  {qid} [{q['type']}] | V1 {row['v1_similarity']} -> V2 {row['v2_similarity']} | "
              f"cov {row['v1_coverage']}->{row['v2_coverage']}")

    print(f"\nStrategy library: {len(get_strategies())} strategies")
    print("Done. Dashboard reads from the DB.")


if __name__ == "__main__":
    main()

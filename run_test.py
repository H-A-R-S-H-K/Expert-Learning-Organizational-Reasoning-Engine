"""Re-run ONLY the held-out questions against the strategies already in the DB.
Does NOT wipe the DB or retrain. Refreshes just the held-out metric rows (upsert).
Useful for re-sampling noisy held-out questions without redoing training.
"""
import time

from src.indexer import build_index
from src.answerer import answer_v1, answer_v2
from src.llm import get_client, sleep_elapsed
from src.learning_store import upsert_metrics, get_strategies
from run_all import _metrics_row, load


def main():
    build_index()
    if not get_strategies():
        print("No strategies in DB — run run_all.py first to build the library.")
        return
    client = get_client()
    tq = {q["id"]: q for q in load("test_questions.json")}
    te = {a["question_id"]: a["answer"] for a in load("test_expert_answers.json")}

    print(f"Re-running {len(tq)} held-out questions against {len(get_strategies())} learned strategies...\n")
    for qid, q in tq.items():
        v1 = answer_v1(q["text"])
        s0 = sleep_elapsed()
        t0 = time.perf_counter()
        v2 = answer_v2(q["text"])
        rt = round((time.perf_counter() - t0) - (sleep_elapsed() - s0), 2)
        row = _metrics_row(qid, q, te[qid], v1, v2, rt, "held-out", client)
        upsert_metrics(row)
        print(f"  {qid} [{q['type']:>18}] V1 {row['v1_similarity']} -> V2 {row['v2_similarity']} "
              f"| cov {row['v1_coverage']}->{row['v2_coverage']} | rt {rt}s")
    print("\nHeld-out metrics refreshed.")


if __name__ == "__main__":
    main()

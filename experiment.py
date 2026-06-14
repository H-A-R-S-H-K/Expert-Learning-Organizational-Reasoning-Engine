"""Phase 3 evaluation harness — computes the 6 success metrics on the held-out test set,
the V1->V2 learning curve, and a calibration comparison (raw LLM confidence vs grounded).

Training questions build the strategy library; the test set is scored against held-out
ground truth that was never used for learning.
"""
import json
import time
from pathlib import Path

from openai import RateLimitError
from src.indexer import build_index
from src.answerer import answer_v1, answer_v2
from src.gap_analyzer import analyze_gap
from src.learning_store import record_learning_event, get_strategies
from src.llm import get_client
from src import evaluation as ev
from src import confidence as cf

DATA = Path("data")
load = lambda n: json.load(open(DATA / n))
GOLD = load("gold_sources.json")

TARGETS = {
    "answer_similarity": 0.75,
    "root_cause": 0.70,
    "evidence_coverage": 0.80,
    "learning_improvement": 0.20,
    "response_time_s": 15.0,
    "scenario_coverage": 1.00,
}


def train():
    if get_strategies():
        print("Strategy library already present — skipping training.\n")
        return
    print("Training strategy library from expert corrections...")
    questions = {q["id"]: q for q in load("questions.json")}
    experts = {a["question_id"]: a["answer"] for a in load("expert_answers.json")}
    for qid, q in questions.items():
        v1 = answer_v1(q["text"])
        gap = analyze_gap(q["text"], v1["answer"], experts[qid])
        record_learning_event(qid, q["text"], gap)
        print(f"  {qid} [{gap['question_type']}]")
    print()


def eval_answer(qid, question, gt, result, client):
    cov = ev.evidence_coverage(
        [c["source_id"] for c in result["retrieved_chunks"]],
        result.get("sources_used", []),
        GOLD.get(qid, []),
    )
    faith = ev.faithfulness(result["answer"], result["retrieved_chunks"], client)
    sim, _ = ev.answer_similarity(question, result["answer"], gt, n=2, client=client)
    rc = ev.root_cause_correct(question, result["answer"], gt, client) if GOLD.get(qid) else None
    grounded = cf.grounded_confidence(faith, cov["retrieval_coverage"], result["answer"])
    return {
        "similarity": sim,
        "retrieval_coverage": cov["retrieval_coverage"],
        "usage_coverage": cov["usage_coverage"],
        "faithfulness": faith,
        "root_cause": rc,
        "raw_confidence": result.get("confidence"),
        "grounded_confidence": grounded,
        "abstained": cf.is_abstention(result["answer"]),
    }


def main():
    build_index()
    train()
    client = get_client()
    test_qs = {q["id"]: q for q in load("test_questions.json")}
    test_experts = {a["question_id"]: a["answer"] for a in load("test_expert_answers.json")}

    records = {}
    learning_curve = {}

    try:
        for qid, q in test_qs.items():
            gt = test_experts[qid]
            t0 = time.perf_counter()
            v2 = answer_v2(q["text"])
            elapsed = round(time.perf_counter() - t0, 2)
            rec = eval_answer(qid, q["text"], gt, v2, client)
            rec["response_time_s"] = elapsed
            rec["type"] = q["type"]
            rec["question"] = q["text"]
            records[qid] = rec

            # learning curve only for transfer pairs
            if q["type"] in ("release_delay", "production_incident"):
                v1 = answer_v1(q["text"])
                s1, _ = ev.answer_similarity(q["text"], v1["answer"], gt, n=2, client=client)
                learning_curve[qid] = {"v1": s1, "v2": rec["similarity"]}
    except RateLimitError as e:
        print(f"\n[!] Hit Groq token cap mid-run — saving partial results ({len(records)} scenarios done).")
        print(f"    {str(e)[:160]}")

    if not records:
        print("No scenarios completed (token budget exhausted). Re-run when the daily quota resets.")
        return

    # ── report ────────────────────────────────────────────────────────────────
    print("=" * 70)
    print("PER-SCENARIO RESULTS")
    print("=" * 70)
    for qid, r in records.items():
        rc = f"{r['root_cause']:.2f}" if r["root_cause"] is not None else "  - "
        cov = f"{r['retrieval_coverage']:.2f}" if r["retrieval_coverage"] is not None else "  - "
        print(f"{qid} [{r['type']:>20}] sim={r['similarity']:.2f} cov={cov} faith={r['faithfulness']:.2f} "
              f"rootcause={rc} rawconf={r['raw_confidence']} grnd={r['grounded_confidence']} "
              f"abstain={r['abstained']} t={r['response_time_s']}s")

    # aggregates over answerable scenarios (exclude absence for sim/cov/rootcause)
    answerable = [r for qid, r in records.items() if GOLD.get(qid)]
    avg_sim = sum(r["similarity"] for r in answerable) / len(answerable)
    avg_cov = sum(r["retrieval_coverage"] for r in answerable) / len(answerable)
    # root-cause metric only applies to causal types (a 'comparison' has no single root cause)
    rcs = [r["root_cause"] for qid, r in records.items()
           if r["root_cause"] is not None and r["type"] != "comparison"]
    avg_rc = sum(rcs) / len(rcs)
    max_t = max(r["response_time_s"] for r in records.values())
    improvements = [(c["v2"] - c["v1"]) / max(c["v1"], 0.01) for c in learning_curve.values()]
    avg_imp = sum(improvements) / len(improvements) if improvements else 0.0

    # calibration: raw LLM confidence vs grounded
    confs_raw, confs_grnd, accs = [], [], []
    for qid, r in records.items():
        correct = 1.0 if (r["abstained"] if not GOLD.get(qid) else r["similarity"] >= 0.7) else 0.0
        if r["raw_confidence"] is not None:
            confs_raw.append(float(r["raw_confidence"]))
            confs_grnd.append(r["grounded_confidence"])
            accs.append(correct)
    ece_raw = cf.compute_ece(confs_raw, accs)
    ece_grnd = cf.compute_ece(confs_grnd, accs)

    print("\n" + "=" * 70)
    print("LEARNING CURVE (held-out transfer, V1 baseline -> V2 learned)")
    print("=" * 70)
    for qid, c in learning_curve.items():
        imp = (c["v2"] - c["v1"]) / max(c["v1"], 0.01) * 100
        print(f"  {qid}: V1={c['v1']:.2f} -> V2={c['v2']:.2f}  ({imp:+.0f}%)")

    print("\n" + "=" * 70)
    print("METRICS vs TARGETS")
    print("=" * 70)
    def row(name, val, target, fmt="{:.2f}", ok=None):
        ok = (val >= target) if ok is None else ok
        print(f"  {name:<28} {fmt.format(val):>8}  target {fmt.format(target):>8}  {'PASS' if ok else 'MISS'}")
    row("Answer similarity", avg_sim, TARGETS["answer_similarity"])
    row("Root cause identification", avg_rc, TARGETS["root_cause"])
    row("Evidence coverage", avg_cov, TARGETS["evidence_coverage"])
    row("Learning improvement", avg_imp, TARGETS["learning_improvement"], "{:.0%}")
    row("Response time (max)", max_t, TARGETS["response_time_s"], "{:.1f}s", ok=max_t < TARGETS["response_time_s"])
    row("Scenario coverage", len(records) / len(test_qs), TARGETS["scenario_coverage"], "{:.0%}")

    print("\n" + "=" * 70)
    print("CONFIDENCE CALIBRATION (lower ECE = better calibrated)")
    print("=" * 70)
    print(f"  Raw LLM self-reported confidence ECE: {ece_raw}")
    print(f"  Grounded (evidence-based) ECE:        {ece_grnd}")
    print(f"  -> grounded confidence is {'better' if ece_grnd < ece_raw else 'not better'} calibrated")

    # persist for the dashboard
    out = {"records": records, "learning_curve": learning_curve,
           "aggregates": {"answer_similarity": round(avg_sim, 3), "root_cause": round(avg_rc, 3),
                          "evidence_coverage": round(avg_cov, 3), "learning_improvement": round(avg_imp, 3),
                          "max_response_time_s": max_t, "scenario_coverage": len(records) / len(test_qs),
                          "ece_raw": ece_raw, "ece_grounded": ece_grnd},
           "targets": TARGETS}
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/eval_results.json", "w"), indent=2)
    print("\nSaved results/eval_results.json")


if __name__ == "__main__":
    main()

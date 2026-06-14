"""Evaluation metrics (custom RAGAS-style, no external eval lib).

- answer_similarity: multi-sample LLM-as-judge coverage of the expert answer (self-consistency ensemble).
- evidence_coverage: retrieval vs usage coverage of the gold source set — distinguishes a
  RETRIEVAL failure (doc never fetched) from a GENERATION failure (fetched but not used).
- faithfulness: fraction of the answer's claims supported by the retrieved context.
- root_cause_correct: does the answer identify the same primary root cause as the expert.
"""
from statistics import mean
from src.llm import chat_json, get_client


def answer_similarity(question: str, answer: str, expert: str, n: int = 3, client=None):
    """Ensemble of n judges (mitigates LLM-judge non-determinism). Returns (mean, scores)."""
    client = client or get_client()
    scores = []
    for _ in range(n):
        r = chat_json(
            [{"role": "system", "content": "You are an evaluation judge. 1.0 = the AI answer covers everything in the expert answer (root cause + key specifics). 0.0 = wrong or empty."},
             {"role": "user", "content": f"Question: {question}\n\nAI Answer: {answer}\n\nExpert Answer: {expert}\n\nReturn JSON: {{\"score\": <float 0.0-1.0>}}"}],
            temperature=0.3, client=client,
        )
        try:
            scores.append(max(0.0, min(1.0, float(r.get("score", 0.5)))))
        except (TypeError, ValueError):
            scores.append(0.5)
    return round(mean(scores), 3), scores


def judge_answer(question: str, answer: str, expert: str, client=None):
    """One call returning both similarity and root-cause match (saves a call vs scoring separately)."""
    client = client or get_client()
    r = chat_json(
        [{"role": "system", "content": "You are an evaluation judge comparing an AI answer to the expert (ground-truth) answer."},
         {"role": "user", "content": f"Question: {question}\n\nAI Answer: {answer}\n\nExpert Answer: {expert}\n\n"
          f"Return JSON: {{\"similarity\": <0.0-1.0, how fully the AI answer covers the expert answer>, "
          f"\"same_root_cause\": <true if the AI identifies the same primary root cause, else false>}}"}],
        temperature=0.0, client=client,
    )
    try:
        sim = max(0.0, min(1.0, float(r.get("similarity", 0.5))))
    except (TypeError, ValueError):
        sim = 0.5
    rc = 1.0 if r.get("same_root_cause") else 0.0
    return round(sim, 3), rc


def evidence_coverage(retrieved_ids: list[str], used_ids: list[str], gold_ids: list[str]) -> dict:
    """retrieval_coverage: did retrieval fetch the gold docs?
       usage_coverage: did the answer actually cite them?
    Gap between the two localizes a generation failure (had it, didn't use it)."""
    if not gold_ids:
        return {"retrieval_coverage": None, "usage_coverage": None, "n_gold": 0}
    g = set(gold_ids)
    rc = len(g & set(retrieved_ids)) / len(g)
    uc = len(g & set(used_ids)) / len(g)
    return {"retrieval_coverage": round(rc, 3), "usage_coverage": round(uc, 3), "n_gold": len(g)}


def faithfulness(answer: str, chunks: list[dict], client=None) -> float:
    """Fraction of answer claims grounded in the retrieved context."""
    client = client or get_client()
    # truncate each chunk to keep judge token cost low
    context = "\n\n".join(f"[{c['source_id']}] {c['text'][:300]}" for c in chunks)
    r = chat_json(
        [{"role": "system", "content": "You check whether an answer is grounded in the given context."},
         {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}\n\nDecompose the answer into factual claims. For each, is it supported by the context? "
          f"(An explicit statement that information is NOT available counts as supported.) "
          f"Return JSON: {{\"supported\": <int>, \"total\": <int>}}"}],
        temperature=0.2, client=client,
    )
    total = r.get("total", 0) or 1
    return round(r.get("supported", 0) / total, 3)


def root_cause_correct(question: str, answer: str, expert: str, client=None) -> float:
    """1.0 if the answer identifies the same primary root cause as the expert, else 0.0."""
    client = client or get_client()
    r = chat_json(
        [{"role": "system", "content": "You judge whether two answers identify the same primary root cause."},
         {"role": "user", "content": f"Question: {question}\n\nAI Answer: {answer}\n\nExpert Answer: {expert}\n\n"
          f"Does the AI answer identify the SAME primary root cause as the expert? Return JSON: {{\"same_root_cause\": true|false}}"}],
        temperature=0.0, client=client,
    )
    return 1.0 if r.get("same_root_cause") else 0.0

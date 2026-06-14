"""Compare a V1 answer against the expert answer and extract:
- gaps: specific facts the AI missed (used for diagnosis, not stored as learning)
- reasoning_strategies: ABSTRACTED, reusable, org-specific strategies (the transferable learning)
- question_type: taxonomy label
- similarity_score: LLM-as-judge coverage score
"""
from src.llm import chat_json, get_client
from src.classifier import TAXONOMY


def llm_similarity_score(client, question: str, answer: str, expert_answer: str):
    prompt = f"""Question: {question}

AI Answer: {answer}

Expert Answer: {expert_answer}

Score how well the AI answer covers the expert answer (0.0 to 1.0).
Consider: correct root cause identified, specific people/PRs/details mentioned, completeness.

Return JSON: {{"score": <float 0.0-1.0>, "reason": "<one sentence>"}}"""
    result = chat_json(
        [{"role": "system", "content": "You are an evaluation judge. 1.0 = covers everything in the expert answer. 0.0 = completely wrong."},
         {"role": "user", "content": prompt}],
        temperature=0.2, client=client,
    )
    return round(float(result.get("score", 0.5)), 3), result.get("reason", "")


def analyze_gap(question: str, v1_answer: str, expert_answer: str, retrieved_chunks: list[dict] = None) -> dict:
    client = get_client()

    gap_prompt = f"""Question: {question}

AI Answer (V1):
{v1_answer}

Expert Answer (ground truth):
{expert_answer}

The expert answer reveals not just WHAT was missing but HOW an expert investigates this
TYPE of question. Extract that transferable method.

Return JSON:
{{
  "question_type": "<one of: {', '.join(TAXONOMY)}>",
  "what_ai_got_right": ["<specific correct fact>", ...],
  "gaps": ["<specific fact in the expert answer the AI missed>", ...],
  "reasoning_strategies": ["<reusable investigative strategy>", ...]
}}

CRITICAL rules for reasoning_strategies:
- They must be ABSTRACTED and REUSABLE for ANY future question of this type — NOT tied to
  this question's specific facts. Do NOT name this question's specific people, PR numbers,
  versions, or services.
- Capture the org-specific investigative habit. Good examples:
  * "For release delays, check whether a mandatory cross-team approval (DBA, security, compliance) was skipped, and check the relevant deployment runbook for which approvals that change class required."
  * "When a process was bypassed, investigate WHY — check whether the engineer was new or misread the policy."
  * "For incidents, look for a recently launched bulk/batch job and compare its load against the documented capacity or rate limit of the affected service."
- BAD (too specific, do not do this): "Jordan Kim was new and skipped DBA review on PR #89."
- Aim for 3-5 strategies."""

    analysis = chat_json(
        [{"role": "system", "content": "You extract transferable, org-specific reasoning strategies from expert corrections — never raw facts."},
         {"role": "user", "content": gap_prompt}],
        temperature=0.2, client=client,
    )

    if analysis.get("question_type") not in TAXONOMY:
        analysis["question_type"] = "other"

    similarity, sim_reason = llm_similarity_score(client, question, v1_answer, expert_answer)
    analysis["similarity_score"] = similarity
    analysis["similarity_reason"] = sim_reason
    analysis["question"] = question
    analysis["v1_answer"] = v1_answer
    analysis["expert_answer"] = expert_answer
    analysis.setdefault("what_ai_got_right", [])
    analysis.setdefault("gaps", [])
    analysis.setdefault("reasoning_strategies", [])
    return analysis

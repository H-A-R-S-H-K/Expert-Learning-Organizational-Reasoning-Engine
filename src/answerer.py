"""Answer generation.
- answer_v1: baseline — hybrid retrieval, no learned strategies.
- answer_v2: learned — classify question type, pull learned strategies + a nearest-correction
  exemplar, run STRATEGY-GUIDED agentic retrieval, and reason with the strategies in-prompt.

Transfer happens with no expert present at inference: strategies/exemplars come from PAST
corrections of the same type, never from this question's ground truth.
"""
import json

from src.llm import chat_json
from src.retriever import retrieve_hybrid, retrieve_agentic
from src.classifier import classify_question
from src.learning_store import get_strategies, get_similar_corrections

SYSTEM_PROMPT = """You are an organizational reasoning engine for Velociti Tech.
Answer strictly using the provided context.

Rules:
- Use ONLY information from the provided context. Never invent or assume facts.
- If the context does not contain enough information, explicitly say
  "I could not find evidence of [X] in the available sources" and lower your confidence.
- Trace your reasoning step by step, citing the source id for each claim.
- Confidence must reflect evidence: high only when the key facts are present in context."""


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        header = f"[{c['source_type'].upper()} | {c['source_id']} | relevance: {c['relevance_score']}]"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _strategy_block(strategies: list[str]) -> str:
    if not strategies:
        return ""
    body = "\n".join(f"- {s}" for s in strategies)
    return (
        "\nLEARNED REASONING STRATEGIES (how an expert investigates this type of question — "
        "apply them, but only state conclusions supported by the context):\n" + body + "\n"
    )


def _exemplar_block(exemplar: dict) -> str:
    if not exemplar:
        return ""
    return (
        "\nEXAMPLE of a well-reasoned answer to a SIMILAR past question (use it only as a model "
        "of depth and structure — its specific facts do NOT apply here):\n"
        f"Q: {exemplar['question']}\nA: {exemplar['expert_answer']}\n"
    )


def generate_answer(question: str, chunks: list[dict], strategies: list[str] = None,
                    exemplar: dict = None) -> dict:
    context = _build_context(chunks)
    prompt = f"""Context from knowledge sources:

{context}
{_strategy_block(strategies)}{_exemplar_block(exemplar)}
---

Question: {question}

Answer strictly from the context above. If key information is missing, say so explicitly.

Return JSON:
{{
  "answer": "<full answer>",
  "sources_used": ["<source_id>", ...],
  "reasoning_trace": ["<step citing source id>", ...],
  "confidence": <0.0-1.0>,
  "confidence_reason": "<why this confidence level>"
}}"""

    raw = chat_json(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": prompt}],
        temperature=0.2,
    )
    raw["question"] = question
    raw["retrieved_chunks"] = chunks
    return raw


# ── high-level entry points ───────────────────────────────────────────────────

def answer_v1(question: str, top_k: int = 8) -> dict:
    """Baseline: hybrid retrieval, no learned strategies."""
    chunks = retrieve_hybrid(question, top_k=top_k)
    result = generate_answer(question, chunks)
    result["version"] = "v1"
    result["question_type"] = None
    result["strategies_used"] = []
    result["queries_used"] = [question]
    return result


def answer_v2(question: str, top_k: int = 8) -> dict:
    """Learned: classify -> strategies + exemplar -> strategy-guided agentic retrieval -> answer."""
    qtype = classify_question(question)
    strategies = [s["strategy"] for s in get_strategies(qtype)]
    exemplars = get_similar_corrections(question, top_n=1)
    exemplar = exemplars[0] if exemplars else None

    guidance = ""
    if strategies:
        guidance = "Apply these investigative strategies when choosing what to search for:\n" + \
                   "\n".join(f"- {s}" for s in strategies)

    ag = retrieve_agentic(question, top_k=top_k, max_hops=2, extra_guidance=guidance)
    result = generate_answer(question, ag["chunks"], strategies=strategies, exemplar=exemplar)
    result["version"] = "v2"
    result["question_type"] = qtype
    result["strategies_used"] = strategies
    result["queries_used"] = ag["queries_used"]
    result["exemplar_question"] = exemplar["question"] if exemplar else None
    return result

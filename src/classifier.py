"""Classify an incoming question into a reasoning type, so V2 can retrieve the
strategies learned for that type. Same taxonomy used by the gap analyzer."""
from src.llm import chat_json

TAXONOMY = [
    "release_delay",
    "production_incident",
    "milestone_blocked",
    "performance_degradation",
    "ownership_change",
    "comparison",
    "design_decision",
    "other",
]


def classify_question(question: str) -> str:
    prompt = f"""Classify this organizational/engineering question into exactly one type.

Question: {question}

Types:
- release_delay: why a release/deploy was delayed
- production_incident: what caused an outage or incident
- milestone_blocked: what is blocking a project/milestone
- performance_degradation: why something got slower/regressed
- ownership_change: who owns a service or why ownership changed
- comparison: comparing two events/entities
- design_decision: why a technical/architectural decision was made
- other: none of the above

Return JSON: {{"type": "<one type from the list>"}}"""
    try:
        result = chat_json(
            [{"role": "system", "content": "You classify questions. Return exactly one type from the list."},
             {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        t = result.get("type", "other")
        return t if t in TAXONOMY else "other"
    except Exception:
        return "other"

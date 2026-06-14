"""Persistence:
- corrections (episodic): one row per expert correction.
- strategies (semantic): reusable strategies tagged by question_type, gated by an LLM
  novelty check so only genuinely-new strategies are added.
- investigation_metrics: per-question V1/V2 metrics for the dashboard (upsert by question_id).
"""
import json
import sqlite3
from pathlib import Path

from src.embeddings import embed, cosine
from src.llm import chat_json

DB_PATH = Path(__file__).parent.parent / "learning_store.db"


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS corrections (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                question_id   TEXT NOT NULL,
                question      TEXT NOT NULL,
                question_type TEXT,
                v1_answer     TEXT,
                expert_answer TEXT,
                gaps          TEXT NOT NULL,
                v1_similarity REAL,
                created_at    DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS strategies (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                question_type      TEXT NOT NULL,
                strategy           TEXT NOT NULL,
                source_question_id TEXT,
                created_at         DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigation_metrics (
                question_id          TEXT PRIMARY KEY,
                split                TEXT,
                question             TEXT,
                question_type        TEXT,
                v1_similarity        REAL,
                v2_similarity        REAL,
                v1_root_cause        REAL,
                v2_root_cause        REAL,
                v1_coverage          REAL,
                v2_coverage          REAL,
                learning_improvement REAL,
                v2_response_time     REAL,
                created_at           DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()


# ── episodic: corrections ─────────────────────────────────────────────────────

def save_correction(question_id: str, question: str, gap_analysis: dict) -> int:
    init_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM corrections WHERE question_id = ?", (question_id,))
        cur = conn.execute(
            """INSERT INTO corrections
               (question_id, question, question_type, v1_answer, expert_answer, gaps, v1_similarity)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (question_id, question, gap_analysis.get("question_type", "other"),
             gap_analysis.get("v1_answer", ""), gap_analysis.get("expert_answer", ""),
             json.dumps(gap_analysis.get("gaps", [])), gap_analysis.get("similarity_score")),
        )
        conn.commit()
        return cur.lastrowid


def get_corrections() -> list[dict]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM corrections ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["gaps"] = json.loads(d["gaps"])
        out.append(d)
    return out


def get_similar_corrections(question: str, exclude_question_id: str = None, top_n: int = 1) -> list[dict]:
    """Nearest past corrections by question embedding — few-shot exemplars (KNN-style)."""
    corrections = [c for c in get_corrections() if c["question_id"] != exclude_question_id]
    if not corrections:
        return []
    qv = embed([question])[0]
    scored = [(cosine(qv, embed([c["question"]])[0]), c) for c in corrections]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_n]]


# ── semantic: strategies (LLM novelty gate) ───────────────────────────────────

def _filter_novel_strategies(question_type: str, candidates: list[str]) -> list[str]:
    """One LLM call: given the existing strategies for this type, return only the candidate
    strategies that add genuinely new guidance. Returns just the indices to add (cheap output)."""
    candidates = [c.strip() for c in candidates if c and c.strip()]
    if not candidates:
        return []
    existing = [s["strategy"] for s in get_strategies(question_type)]
    if not existing:
        return candidates  # nothing to compare against — all are new

    existing_block = "\n".join(f"- {e}" for e in existing)
    cand_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
    prompt = f"""Existing reasoning strategies already learned for '{question_type}' questions:
{existing_block}

Candidate new strategies:
{cand_block}

Return the numbers of ONLY the candidates that add genuinely new guidance not already covered
above (compare by meaning, not wording). Omit any candidate that just restates an existing one.
Return JSON: {{"add_indices": [<candidate numbers to add>]}}"""
    try:
        r = chat_json(
            [{"role": "system", "content": "You decide which candidate strategies are genuinely new vs already covered. Return only indices."},
             {"role": "user", "content": prompt}],
            temperature=0.0,
        )
        idxs = r.get("add_indices", [])
        return [candidates[i - 1] for i in idxs if isinstance(i, int) and 1 <= i <= len(candidates)]
    except Exception:
        return candidates  # fail open — better to over-add than lose a strategy


def add_strategies(question_type: str, strategies: list[str], source_question_id: str) -> int:
    init_db()
    novel = _filter_novel_strategies(question_type, strategies)
    with _get_conn() as conn:
        for s in novel:
            conn.execute(
                "INSERT INTO strategies (question_type, strategy, source_question_id) VALUES (?, ?, ?)",
                (question_type, s, source_question_id),
            )
        conn.commit()
    return len(novel)


def get_strategies(question_type: str = None) -> list[dict]:
    init_db()
    with _get_conn() as conn:
        if question_type:
            rows = conn.execute(
                "SELECT * FROM strategies WHERE question_type = ? ORDER BY created_at", (question_type,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM strategies ORDER BY question_type, created_at").fetchall()
    return [dict(r) for r in rows]


def record_learning_event(question_id: str, question: str, gap_analysis: dict) -> dict:
    correction_id = save_correction(question_id, question, gap_analysis)
    added = add_strategies(
        gap_analysis.get("question_type", "other"),
        gap_analysis.get("reasoning_strategies", []),
        question_id,
    )
    return {"correction_id": correction_id, "strategies_added": added}


# ── investigation metrics (dashboard) ─────────────────────────────────────────

_METRIC_COLS = ["v1_similarity", "v2_similarity", "v1_root_cause", "v2_root_cause",
                "v1_coverage", "v2_coverage", "learning_improvement", "v2_response_time"]


def upsert_metrics(rec: dict):
    """Insert/replace one question's metrics row (upsert by question_id)."""
    init_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM investigation_metrics WHERE question_id = ?", (rec["question_id"],))
        conn.execute(
            f"""INSERT INTO investigation_metrics
                (question_id, split, question, question_type, {', '.join(_METRIC_COLS)})
                VALUES (?, ?, ?, ?, {', '.join(['?'] * len(_METRIC_COLS))})""",
            (rec["question_id"], rec.get("split"), rec.get("question", ""), rec.get("question_type", ""),
             *[rec.get(c) for c in _METRIC_COLS]),
        )
        conn.commit()


def get_metrics(split: str = None) -> list[dict]:
    init_db()
    with _get_conn() as conn:
        if split:
            rows = conn.execute("SELECT * FROM investigation_metrics WHERE split = ? ORDER BY created_at", (split,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM investigation_metrics ORDER BY created_at").fetchall()
    return [dict(r) for r in rows]


def get_metric_averages(split: str) -> dict | None:
    rows = get_metrics(split)
    if not rows:
        return None
    def avg(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    out = {"n": len(rows)}
    out.update({c: avg(c) for c in _METRIC_COLS})
    return out

"""Hybrid retrieval: dense (vector) + sparse (BM25) fused with Reciprocal Rank Fusion,
plus a bounded agentic loop that decomposes a question into sub-queries."""
import re
import chromadb
from rank_bm25 import BM25Okapi
from pathlib import Path

from src.indexer import load_all_chunks
from src.llm import chat_json
from src.embeddings import get_model as _get_model

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "knowledge_base"

_collection = None
_bm25 = None
_bm25_chunks = None


# ── lazy singletons ───────────────────────────────────────────────────────────

def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def _tokenize(text: str) -> list[str]:
    # keep identifiers like v2.3.1, transactions_v2, issue-234 as single tokens
    return re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())


def _get_bm25():
    global _bm25, _bm25_chunks
    if _bm25 is None:
        _bm25_chunks = load_all_chunks()
        corpus = [_tokenize(c["text"]) for c in _bm25_chunks]
        _bm25 = BM25Okapi(corpus)
    return _bm25, _bm25_chunks


def _chunk_view(c: dict, score: float, score_key: str) -> dict:
    return {
        "text": c["text"],
        "source_type": c["source_type"],
        "source_id": c["source_id"],
        "title": c["title"],
        "relevance_score": round(float(score), 4),
        score_key: round(float(score), 4),
    }


# ── individual retrievers ─────────────────────────────────────────────────────

def retrieve_vector(query: str, top_k: int = 8) -> list[dict]:
    model = _get_model()
    collection = _get_collection()
    embedding = model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for i in range(len(results["ids"][0])):
        md = results["metadatas"][0][i]
        out.append({
            "text": results["documents"][0][i],
            "source_type": md["source_type"],
            "source_id": md["source_id"],
            "title": md["title"],
            "relevance_score": round(1 - results["distances"][0][i] / 2, 4),
            "vector_score": round(1 - results["distances"][0][i] / 2, 4),
        })
    return out


def retrieve_bm25(query: str, top_k: int = 8) -> list[dict]:
    bm25, chunks = _get_bm25()
    scores = bm25.get_scores(_tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in ranked[:top_k]:
        if scores[i] <= 0:
            break
        out.append(_chunk_view(chunks[i], scores[i], "bm25_score"))
    return out


# ── hybrid fusion (RRF) ───────────────────────────────────────────────────────

def retrieve_hybrid(query: str, top_k: int = 8, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion of vector + BM25 rankings. RRF is normalization-free:
    it ranks by Σ 1/(k + rank) across the two rankers."""
    pool = max(top_k * 2, 12)
    vec = retrieve_vector(query, top_k=pool)
    bm = retrieve_bm25(query, top_k=pool)

    rrf: dict[str, float] = {}
    info: dict[str, dict] = {}
    for rank, c in enumerate(vec):
        sid = c["source_id"]
        rrf[sid] = rrf.get(sid, 0.0) + 1.0 / (k + rank + 1)
        info[sid] = c
    for rank, c in enumerate(bm):
        sid = c["source_id"]
        rrf[sid] = rrf.get(sid, 0.0) + 1.0 / (k + rank + 1)
        info.setdefault(sid, c)

    ranked = sorted(rrf, key=lambda s: rrf[s], reverse=True)[:top_k]
    results = []
    for sid in ranked:
        c = dict(info[sid])
        c["relevance_score"] = round(rrf[sid], 4)
        c["rrf_score"] = round(rrf[sid], 4)
        results.append(c)
    return results


# default retrieval entry point (now hybrid)
def retrieve(query: str, top_k: int = 8) -> list[dict]:
    return retrieve_hybrid(query, top_k=top_k)


def retrieve_multi(queries: list[str], top_k: int = 5) -> list[dict]:
    """Hybrid-retrieve for several queries, dedupe by source_id, keep best score."""
    seen: dict[str, dict] = {}
    for q in queries:
        for c in retrieve_hybrid(q, top_k=top_k):
            sid = c["source_id"]
            if sid not in seen or c["relevance_score"] > seen[sid]["relevance_score"]:
                seen[sid] = c
    return sorted(seen.values(), key=lambda c: c["relevance_score"], reverse=True)


# ── bounded agentic retrieval ─────────────────────────────────────────────────

def _decompose(question: str, extra_guidance: str = "") -> list[str]:
    guidance = f"\n{extra_guidance}\n" if extra_guidance else ""
    prompt = f"""Question: {question}
{guidance}
Generate 2-3 short natural-language sub-queries to search an internal knowledge base
(Slack threads, issue tickets, wiki/runbooks, PRs) for the evidence needed to answer.
Each should target a different facet (e.g. the incident ticket, the policy/runbook, the
PR/commit responsible). Plain descriptive phrases — no operators.

Return JSON: {{"queries": ["<q1>", "<q2>", "<q3>"]}}"""
    try:
        result = chat_json(
            [{"role": "system", "content": "Generate focused internal-KB search queries. No web-search syntax."},
             {"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return [q for q in result.get("queries", []) if isinstance(q, str)][:3]
    except Exception:
        return []


def retrieve_agentic(question: str, top_k: int = 8, max_hops: int = 2,
                     extra_guidance: str = "") -> dict:
    """Hop 1: hybrid retrieve on the question. Hops 2..N: decompose into sub-queries
    and hybrid-retrieve each, merging unique docs. Bounded by max_hops to control latency.
    Returns {chunks, queries_used}."""
    pool: dict[str, dict] = {}
    for c in retrieve_hybrid(question, top_k=top_k):
        pool[c["source_id"]] = c

    queries_used = [question]
    if max_hops > 1:
        subqs = _decompose(question, extra_guidance)
        for sq in subqs:
            queries_used.append(sq)
            for c in retrieve_hybrid(sq, top_k=4):
                pool.setdefault(c["source_id"], c)

    chunks = sorted(pool.values(), key=lambda c: c["relevance_score"], reverse=True)[:top_k + 4]
    return {"chunks": chunks, "queries_used": queries_used}

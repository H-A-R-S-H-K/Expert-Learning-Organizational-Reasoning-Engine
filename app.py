"""Streamlit UI for the Expert-Learning Organizational Reasoning Engine.

- Investigate: full loop on the TRAINING questions (V1 -> expert -> gap -> learn -> V2),
  records per-investigation metrics.
- Transfer Demo: HELD-OUT question answered V1 vs V2 using the learned strategy library.
- Dashboard: strategy library + two metric sections (investigations vs held-out), V1 vs V2.
"""
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.indexer import build_index
from src.answerer import answer_v1, answer_v2
from src.gap_analyzer import analyze_gap
from src.learning_store import (record_learning_event, get_strategies, get_corrections,
                                init_db, upsert_metrics, get_metric_averages)
from src.evaluation import judge_answer, evidence_coverage
from src.llm import get_client, sleep_elapsed

DATA = Path(__file__).parent / "data"
SOURCE_ICON = {"slack": "💬", "issue": "🎫", "wiki": "📄", "repo": "🔀"}


@st.cache_resource(show_spinner="Building knowledge index...")
def _index():
    return build_index()


def _load(name):
    return json.load(open(DATA / name))


GOLD = _load("gold_sources.json")


def _coverage(qid, chunks):
    c = evidence_coverage([x["source_id"] for x in chunks], [], GOLD.get(qid, []))
    return c["retrieval_coverage"]


def _sources(chunks):
    for c in chunks:
        icon = SOURCE_ICON.get(c["source_type"], "📌")
        st.markdown(f"{icon} `{c['source_id']}` — {c['title'][:46]}  ·  `{c['relevance_score']}`")


def _answer_block(res):
    st.markdown(res["answer"])
    with st.expander("Reasoning trace"):
        for i, s in enumerate(res.get("reasoning_trace", []), 1):
            st.markdown(f"{i}. {s}")
    conf = res.get("confidence", 0)
    color = "green" if conf and conf >= 0.8 else "orange" if conf and conf >= 0.5 else "red"
    st.markdown(f"**Model confidence:** :{color}[{conf}] — {res.get('confidence_reason','')}")


def _metrics_section(title, caption, avg):
    st.subheader(title)
    st.caption(caption)
    if not avg:
        st.info("No data yet — run `python run_all.py`, or do investigations.")
        return
    st.caption(f"Averaged over {avg['n']} question(s)")
    df = pd.DataFrame([
        {"Metric": "Answer similarity", "V1": avg["v1_similarity"], "V2": avg["v2_similarity"]},
        {"Metric": "Root cause", "V1": avg["v1_root_cause"], "V2": avg["v2_root_cause"]},
        {"Metric": "Evidence coverage", "V1": avg["v1_coverage"], "V2": avg["v2_coverage"]},
    ]).set_index("Metric")
    st.table(df)
    c1, c2 = st.columns(2)
    li = avg["learning_improvement"]
    c1.metric("Learning improvement (V1→V2)", f"{li*100:+.0f}%" if li is not None else "—")
    rt = avg["v2_response_time"]
    c2.metric("Response time (V2)", f"{rt}s" if rt is not None else "—")


st.set_page_config(page_title="Organizational Reasoning Engine", page_icon="🧠", layout="wide")
_index()
init_db()

with st.sidebar:
    st.title("🧠 Reasoning Engine")
    st.caption("Velociti Tech — learns how experts reason")
    page = st.radio("Page", ["Investigate", "Transfer Demo", "Dashboard"], label_visibility="collapsed")
    st.divider()
    st.metric("Strategies learned", len(get_strategies()))
    st.metric("Corrections recorded", len(get_corrections()))
    st.caption("Knowledge base: 27 docs (Slack · Issues · Wiki · Repo)")

training_qs = _load("questions.json")
held_qs = _load("test_questions.json")
train_experts = {a["question_id"]: a["answer"] for a in _load("expert_answers.json")}
test_experts = {a["question_id"]: a["answer"] for a in _load("test_expert_answers.json")}


# ══ INVESTIGATE (training questions only) ══════════════════════════════════════
if page == "Investigate":
    st.title("AI Investigation")
    st.caption("V1 answer → expert answer → gap analysis → learning event → V2. Records metrics.")

    labels = [q["text"] for q in training_qs]
    idx = st.selectbox("Question feed (training set)", range(len(training_qs)), format_func=lambda i: labels[i])
    q = training_qs[idx]

    if st.session_state.get("inv_qid") != q["id"]:
        for k in ["v1", "gap", "v2", "metrics"]:
            st.session_state.pop(k, None)
        st.session_state.inv_qid = q["id"]

    st.info(f"**{q['text']}**  ·  *asked by {q['asked_by']}*")

    if st.button("🔍 Investigate (V1)", use_container_width=True) or "v1" in st.session_state:
        if "v1" not in st.session_state:
            with st.spinner("Hybrid retrieval + reasoning..."):
                st.session_state.v1 = answer_v1(q["text"])
        v1 = st.session_state.v1
        st.divider()
        st.subheader("V1 — baseline (hybrid retrieval, no learned strategies)")
        a, b = st.columns([2, 1])
        with a:
            _answer_block(v1)
        with b:
            st.markdown("**Retrieved sources**")
            _sources(v1["retrieved_chunks"])

        st.divider()
        st.subheader("Expert answer (ground truth)")
        expert_text = st.text_area("Expert answer", value=train_experts.get(q["id"], ""), height=150)

        if st.button("📊 Run gap analysis + learn", disabled=not expert_text.strip()) or "gap" in st.session_state:
            if "gap" not in st.session_state:
                with st.spinner("Comparing, extracting reusable strategies..."):
                    gap = analyze_gap(q["text"], v1["answer"], expert_text.strip())
                    info = record_learning_event(q["id"], q["text"], gap)
                    gap["_added"] = info["strategies_added"]
                    st.session_state.gap = gap
            gap = st.session_state.gap

            st.divider()
            st.subheader("Gap analysis")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**✅ AI got right**")
                for x in gap.get("what_ai_got_right", []):
                    st.success(x)
            with c2:
                st.markdown("**❌ Gaps**")
                for x in gap.get("gaps", []):
                    st.error(x)
            st.markdown(f"**Type:** `{gap.get('question_type')}` · **V1 similarity:** `{gap.get('similarity_score')}` "
                        f"· **{gap.get('_added', 0)} new strategies added** (novelty-gated)")

            st.subheader("🎓 Strategies captured")
            for s in gap.get("reasoning_strategies", []):
                st.info(s)

            st.divider()
            st.subheader("V2 — re-run with learned strategies")
            if st.button("🔄 Generate V2") or "v2" in st.session_state:
                if "v2" not in st.session_state:
                    with st.spinner("Classify → strategies + exemplar → strategy-guided retrieval → metrics..."):
                        s0 = sleep_elapsed()
                        t0 = time.perf_counter()
                        v2 = answer_v2(q["text"])
                        rt = round((time.perf_counter() - t0) - (sleep_elapsed() - s0), 2)
                        client = get_client()
                        s1, rc1 = judge_answer(q["text"], v1["answer"], expert_text.strip(), client)
                        s2, rc2 = judge_answer(q["text"], v2["answer"], expert_text.strip(), client)
                        upsert_metrics({
                            "question_id": q["id"], "split": "training", "question": q["text"],
                            "question_type": v2["question_type"],
                            "v1_similarity": s1, "v2_similarity": s2,
                            "v1_root_cause": rc1, "v2_root_cause": rc2,
                            "v1_coverage": _coverage(q["id"], v1["retrieved_chunks"]),
                            "v2_coverage": _coverage(q["id"], v2["retrieved_chunks"]),
                            "learning_improvement": round((s2 - s1) / max(s1, 0.01), 3),
                            "v2_response_time": rt,
                        })
                        st.session_state.v2 = v2
                        st.session_state.metrics = (s1, s2)
                v2 = st.session_state.v2
                s1, s2 = st.session_state.metrics
                st.caption(f"Classified `{v2['question_type']}` · {len(v2['strategies_used'])} strategies · "
                           f"sub-queries: {v2['queries_used'][1:]}")
                ca, cb = st.columns(2)
                with ca:
                    st.markdown(f"**V1** (similarity {s1})")
                    st.markdown(st.session_state.v1["answer"])
                with cb:
                    st.markdown(f"**V2** (similarity {s2})")
                    st.markdown(v2["answer"])
                v1_ids = {c["source_id"] for c in st.session_state.v1["retrieved_chunks"]}
                new_docs = [c["source_id"] for c in v2["retrieved_chunks"] if c["source_id"] not in v1_ids]
                if new_docs:
                    st.success(f"Strategy-guided retrieval surfaced new evidence: `{'`, `'.join(new_docs)}`")
                st.caption("Metrics recorded → see Dashboard › Investigations.")


# ══ TRANSFER DEMO (held-out) ═══════════════════════════════════════════════════
elif page == "Transfer Demo":
    st.title("Transfer Demo — learning that generalizes")
    st.caption("A HELD-OUT question answered V1 vs V2. V2 uses strategies learned from OTHER "
               "questions of the same type — its own expert answer is never used.")

    labels = [f"{q['text']}  ({q.get('type')})" for q in held_qs]
    idx = st.selectbox("Held-out question", range(len(held_qs)), format_func=lambda i: labels[i])
    q = held_qs[idx]

    if not get_strategies():
        st.warning("No strategies learned yet. Investigate the training questions (or run run_all.py) first.")
    elif st.button("Run V1 vs V2", use_container_width=True):
        with st.spinner("Answering with baseline and learned models..."):
            v1 = answer_v1(q["text"])
            v2 = answer_v2(q["text"])
        a, b = st.columns(2)
        with a:
            st.subheader("V1 — baseline")
            _answer_block(v1)
            st.caption("Retrieved: " + ", ".join(c["source_id"] for c in v1["retrieved_chunks"]))
        with b:
            st.subheader("V2 — learned")
            _answer_block(v2)
            st.caption(f"Type `{v2['question_type']}` · {len(v2['strategies_used'])} strategies applied")
            st.caption("Retrieved: " + ", ".join(c["source_id"] for c in v2["retrieved_chunks"]))
        v1_ids = {c["source_id"] for c in v1["retrieved_chunks"]}
        new_docs = [c["source_id"] for c in v2["retrieved_chunks"] if c["source_id"] not in v1_ids]
        if new_docs:
            st.success(f"V2 recovered evidence V1 missed via learned strategy: `{'`, `'.join(new_docs)}`")
        if v2["strategies_used"]:
            with st.expander("Strategies applied (learned from other questions)"):
                for s in v2["strategies_used"]:
                    st.info(s)


# ══ DASHBOARD ══════════════════════════════════════════════════════════════════
elif page == "Dashboard":
    st.title("Learning Dashboard")

    _metrics_section("1 · Investigations", "Average over training questions investigated so far.",
                     get_metric_averages("training"))
    st.divider()
    _metrics_section("2 · Held-out", "Average over held-out questions (true transfer; ground truth never used for learning).",
                     get_metric_averages("held-out"))

    st.divider()
    st.subheader("Strategy library (semantic memory)")
    strategies = get_strategies()
    if not strategies:
        st.info("No strategies yet.")
    else:
        by_type = {}
        for s in strategies:
            by_type.setdefault(s["question_type"], []).append(s["strategy"])
        for t, items in by_type.items():
            with st.expander(f"{t}  ({len(items)})"):
                for s in items:
                    st.markdown(f"- {s}")

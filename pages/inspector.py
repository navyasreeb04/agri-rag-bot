import streamlit as st
from langchain_community.retrievers import BM25Retriever
from db import get_corpus_sources, init_db, is_timestamp_stale
import rag_pipeline
from config import TOP_K_BM25
from tracing import init_tracing

init_tracing()
init_db()


st.set_page_config(page_title="AgriAssist | Retrieval & Critic Inspector", page_icon="🔍", layout="wide")
if not st.session_state.get("auth_user"):
    st.warning("Please sign in on the main AgriAssist page first.")
    if st.button("← Go to Sign In"):
        st.switch_page("app.py")
    st.stop()

if st.button("← Back to Chat", type="primary"):
    if st.session_state.get("return_conversation_id"):
        st.session_state["conversation_id"] = st.session_state["return_conversation_id"]
    st.switch_page("app.py")

st.title("🔍 Retrieval & Critic Inspector")
st.caption("Inspect dense (FAISS), sparse (BM25), reranked chunks, CRAG execution trace, and corpus freshness.")

vectorstore = rag_pipeline.vectorstore
bm25_retriever = getattr(rag_pipeline, "bm25_retriever", None)
if bm25_retriever is None and hasattr(rag_pipeline, "_chunks"):
    bm25_retriever = BM25Retriever.from_documents(rag_pipeline._chunks)
    bm25_retriever.k = TOP_K_BM25

query = st.text_input(
    "Enter a query to inspect the pipeline:",
    placeholder="e.g., What is the recommended seed rate and spacing for CO 51 rice?",
)

if st.button("Trace It", type="primary") and query.strip():
    with st.spinner("Running LangGraph CRAG pipeline..."):
        st.session_state["inspector_res"] = rag_pipeline.run_agent(query.strip())
        st.session_state["inspector_query"] = query.strip()

res = st.session_state.get("inspector_res")
active_query = st.session_state.get("inspector_query", query.strip())

if res:
    col1, col2, col3, col4 = st.columns(4)
    grounding_val = res.get("grounding")
    col1.metric(
        "Grounding Score",
        f"{grounding_val:.2f}" if grounding_val is not None else "Skipped",
    )
    col2.metric("LLM Calls (Loop)", res.get("llm_calls", 0))
    col3.metric("Final Sources", len(res.get("sources", [])))
    col4.metric("Detected Style", res.get("language_style", "english"))

    st.divider()
    st.subheader("Generated Answer")
    st.markdown(res.get("answer", ""))

    st.divider()
    st.subheader("CRAG Execution Trace")
    for idx, step in enumerate(res.get("trace", []), start=1):
        st.info(f"**{idx}. {str(step[0]).upper()}**: {step[1:]}")

    st.divider()
    st.subheader("Retrieved Chunks (Side-by-Side)")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Dense (FAISS — Unfiltered Top 5)**")
        dense_docs = vectorstore.similarity_search(active_query, k=5) if active_query else []
        if not dense_docs:
            st.caption("No dense chunks returned.")
        for d in dense_docs:
            meta = d.metadata or {}
            ingested = meta.get("ingested_at", "")
            ing_tag = f" · ingested `{ingested[:10]}`" if ingested else ""
            disp_page = rag_pipeline._normalize_display_page(meta, False)
            st.caption(
                f"`{meta.get('source', '?')}` p.{disp_page} "
                f"({meta.get('category', '?')}){ing_tag}"
            )
            st.text(d.page_content[:220])

    with c2:
        st.markdown("**Sparse (BM25 Top K)**")
        sparse_docs = bm25_retriever.invoke(active_query) if (bm25_retriever and active_query) else []
        if not sparse_docs:
            st.caption("No BM25 chunks returned.")
        for d in sparse_docs:
            meta = d.metadata or {}
            ingested = meta.get("ingested_at", "")
            ing_tag = f" · ingested `{ingested[:10]}`" if ingested else ""
            disp_page = rag_pipeline._normalize_display_page(meta, False)
            st.caption(
                f"`{meta.get('source', '?')}` p.{disp_page} "
                f"({meta.get('category', '?')}){ing_tag}"
            )
            st.text(d.page_content[:220])

    with c3:
        st.markdown("**Final (After Rerank & Filter)**")
        final_sources = res.get("sources", [])
        if not final_sources:
            st.caption("No final reranked chunks.")
        for d in final_sources:
            ingested = d.get("ingested_at", "")
            ing_tag = f" · ingested `{ingested[:10]}`" if ingested else ""
            st.caption(
                f"`{d.get('file', '?')}` p.{d.get('page', '?')} "
                f"({d.get('category', '?')}){ing_tag}"
            )
            st.text((d.get("preview") or "")[:220])

st.divider()
with st.expander("📦 Indexed Corpus Freshness (`corpus_sources`)", expanded=False):
    corpus_map = get_corpus_sources()
    if not corpus_map:
        st.caption("No entries in `corpus_sources` yet. Run `python ingest.py` to populate tracking metadata.")
    else:
        for src_key, info in sorted(corpus_map.items()):
            if not isinstance(info, dict):
                continue
            stale = is_timestamp_stale(info.get("last_ingested_at"))
            freshness_label = "⚠️ Stale (>30d)" if stale else "✅ Fresh"
            st.markdown(
                f"- **{info.get('filename', src_key)}** (`{info.get('category', 'unknown')}`) — "
                f"**{info.get('chunk_count', 0)}** chunks · {freshness_label} · "
                f"last ingested: `{info.get('last_ingested_at') or 'Never'}`"
            )
"""Standalone retrieval benchmark: category/source check + recall@k over gold_questions_new_3.json."""
import json
import re
from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.retrievers import BM25Retriever

from config import TOP_K_BM25, TOP_K_DENSE, TOP_K_RERANK
from rag_pipeline import _chunks, _cross_encoder, vectorstore

GOLD_PATH = Path("gold_questions_new.json")
VALID_CATEGORIES = {"crop_manuals", "machinery_tech", "economics_policy", "generic_knowledge"}
STOP_TOKENS = {
    "what", "when", "which", "with", "from", "that", "this",
    "area", "region", "between", "versus", "according", "describe",
}

_BM25_CACHE: BM25Retriever | None = None


def norm_num(s: str) -> str:
    """Ignore spaces and commas so formatted numbers like '1,59,000' match '159000'."""
    return re.sub(r"[\s,]+", "", (s or "").lower())


def norm_text(s: str) -> str:
    """Normalize whitespace and punctuation for word-token extraction."""
    cleaned = re.sub(r"[^\w\s.]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_gold_payload(raw_text: str) -> list[dict]:
    data = json.loads(raw_text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("questions"), list):
        return data["questions"]
    raise ValueError("Gold file must be a JSON list or a dict with a 'questions' list.")


def _get_bm25(k_pool: int) -> BM25Retriever:
    global _BM25_CACHE
    if _BM25_CACHE is None:
        _BM25_CACHE = BM25Retriever.from_documents(_chunks)
    _BM25_CACHE.k = max(TOP_K_BM25, k_pool)
    return _BM25_CACHE


def _extract_doc_sources(docs) -> list[str]:
    sources: list[str] = []
    for d in docs:
        meta = getattr(d, "metadata", {}) or {}
        src = meta.get("source") or meta.get("source_doc") or meta.get("file_name") or ""
        if src:
            sources.append(Path(str(src)).name.lower())
    return sources


def _retrieve_candidates(query: str, category: str | None = None, k_pool: int = 12):
    bm25 = _get_bm25(k_pool)

    if category and category in VALID_CATEGORIES:
        dense = vectorstore.as_retriever(
            search_kwargs={"k": max(TOP_K_DENSE, k_pool), "filter": {"category": category}}
        )
    else:
        dense = vectorstore.as_retriever(search_kwargs={"k": max(TOP_K_DENSE, k_pool)})

    hybrid = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.6, 0.4])
    docs = hybrid.invoke(query)
    reranker = CrossEncoderReranker(model=_cross_encoder, top_n=max(TOP_K_RERANK, 10))
    return reranker.compress_documents(docs, query) if docs else []


def _expected_source_from_item(item: dict) -> str:
    raw = item.get("source_doc") or item.get("source") or item.get("doc") or ""
    clean = Path(str(raw)).name.lower().strip()
    if clean in {"", "knowledge_base_corpus", "none", "n/a"}:
        return ""
    return clean


def _target_terms_from_item(item: dict) -> list[str]:
    must_inc = item.get("must_include") or []
    if must_inc:
        terms = [norm_num(str(t)) for t in must_inc if str(t).strip()]
        if terms:
            return terms

    ref = (item.get("ref") or item.get("expected_answer") or "").strip()
    ref_norm = norm_text(ref)
    if ref and not ref_norm.startswith(("not_found", "paste ", "from ", "list varieties")):
        ref_tokens = [t for t in re.findall(r"[a-z0-9.]{3,}", ref_norm) if t not in STOP_TOKENS]
        if ref_tokens:
            return list(dict.fromkeys(ref_tokens))[:12]

    q_text = norm_text(item.get("q") or item.get("question") or "")
    q_tokens = [t for t in re.findall(r"[a-z0-9]{4,}", q_text) if t not in STOP_TOKENS]
    return list(dict.fromkeys(q_tokens))


def main(show_misses: bool = True):
    gold = _parse_gold_payload(GOLD_PATH.read_text(encoding="utf-8"))

    for k in (3, 5, 10):
        hits = total = cat_matches = src_matches = src_checked = 0
        misses: list[str] = []

        for item in gold:
            cat = item.get("category", "")
            expect = item.get("expect")
            if expect == "refuse" or cat == "unanswerable_abstain":
                continue

            q_text = (item.get("q") or item.get("question") or "").strip()
            if not q_text:
                continue

            total += 1
            expected_src = _expected_source_from_item(item)
            target_terms = _target_terms_from_item(item)

            docs = _retrieve_candidates(q_text, category=cat, k_pool=max(12, k))[:k]
            if not docs:
                misses.append(f"[k={k}] EMPTY: {q_text[:70]}")
                continue

            if cat in VALID_CATEGORIES and any((d.metadata or {}).get("category") == cat for d in docs):
                cat_matches += 1

            retrieved_srcs = _extract_doc_sources(docs)
            if expected_src:
                src_checked += 1
                if expected_src in retrieved_srcs:
                    src_matches += 1

            blob_num = norm_num(" ".join(d.page_content for d in docs))
            matched = sum(1 for term in target_terms if term in blob_num)
            ratio = (matched / len(target_terms)) if target_terms else 0.0
            if ratio >= 0.4:
                hits += 1
            elif show_misses and k == 5:
                misses.append(
                    f"ratio={ratio:.2f} (exp={expected_src}, srcs={retrieved_srcs[:3]}): {q_text[:65]}"
                )

        src_part = (
            f" | doc_hit@{k}: {src_matches}/{src_checked} ({src_matches / max(src_checked, 1):.0%})"
            if src_checked
            else ""
        )
        print(
            f"k={k:2d} | recall@{k}: {hits}/{total} ({hits / max(total, 1):.0%}) | "
            f"category_hit@{k}: {cat_matches}/{total} ({cat_matches / max(total, 1):.0%}){src_part}"
        )

        if show_misses and k == 5 and misses:
            print("  Sample k=5 misses:")
            for m in misses[:10]:
                print(f"    - {m}")


if __name__ == "__main__":
    main()
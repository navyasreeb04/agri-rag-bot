import json
from pathlib import Path

from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import TOP_K_BM25, TOP_K_DENSE
from rag_pipeline import _chunks, _cross_encoder, router_llm, vectorstore

GOLD_PATH = Path("gold_questions.json")
OUT_PATH = Path("gold_questions_populated.json")

EXTRACT_PROMPT = ChatPromptTemplate.from_template(
    "Extract a concise, exact ground-truth reference answer (1-3 sentences, preserving exact numbers, varieties, "
    "doses, spacing, or rules) ONLY from the provided chunks. If the chunks do not contain the answer, reply 'NOT_FOUND'.\n\n"
    "Question: {question}\n\n"
    "Chunks:\n{context}\n\n"
    "Exact Reference:"
)


def _get_top_chunks(question: str, category: str):
    bm25 = BM25Retriever.from_documents(_chunks)
    bm25.k = max(TOP_K_BM25, 12)
    if category in {"crop_manuals", "machinery_tech", "economics_policy", "generic_knowledge"}:
        dense = vectorstore.as_retriever(search_kwargs={"k": max(TOP_K_DENSE, 12), "filter": {"category": category}})
    else:
        dense = vectorstore.as_retriever(search_kwargs={"k": max(TOP_K_DENSE, 12)})

    hybrid = EnsembleRetriever(retrievers=[dense, bm25], weights=[0.6, 0.4])
    docs = hybrid.invoke(question)
    reranker = CrossEncoderReranker(model=_cross_encoder, top_n=5)
    return reranker.compress_documents(docs, question) if docs else []


def main():
    data = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    chain = EXTRACT_PROMPT | router_llm | StrOutputParser()

    for item in data["questions"]:
        if item.get("expect") != "answer":
            continue
        ref = (item.get("ref") or "").strip()
        if ref and not ref.lower().startswith(("paste ", "from ", "list varieties")):
            continue

        docs = _get_top_chunks(item["q"], item.get("category", ""))
        context = "\n\n".join(
            f"[{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')}] {d.page_content}"
            for d in docs
        )
        extracted = chain.invoke({"question": item["q"], "context": context}).strip()
        sources_used = [f"{d.metadata.get('source')} p.{d.metadata.get('page')}" for d in docs[:3]]

        item["ref"] = extracted
        item["verified_sources"] = sources_used
        print(f"Q: {item['q']}\n  -> {extracted}\n  Sources: {sources_used}\n")

    OUT_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}. Review any 'NOT_FOUND' entries, then copy to gold_questions.json.")


if __name__ == "__main__":
    main()
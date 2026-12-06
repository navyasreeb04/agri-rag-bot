import argparse
import json
import os
import pickle
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import fitz  # pymupdf
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings
from nltk import download as nltk_download

from config import CHUNKS_PATH, DATA_DIR, EMBED_MODEL, FAISS_DIR, MANIFEST_PATH, OLLAMA_BASE_URL
from db import compute_file_sha256, get_corpus_sources, init_db, upsert_corpus_source

nltk_download("punkt", quiet=True)
nltk_download("punkt_tab", quiet=True)

LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl", "\u03d0": "fi",
}

VALID_CORPUS_CATEGORIES = {"crop_manuals", "machinery_tech", "economics_policy", "generic_knowledge"}


def normalise(text: str) -> str:
    for bad, good in LIGATURES.items():
        text = text.replace(bad, good)
    return unicodedata.normalize("NFKC", text)


def _nearest_heading_above(page: fitz.Page, table_bbox: tuple) -> str:
    """Find the closest non-empty text blocks immediately above the table."""
    top_y = table_bbox[1]
    candidates = []
    for b in page.get_text("blocks"):
        if b[6] != 0:
            continue
        txt = " ".join(b[4].split()).strip()
        if not txt:
            continue
        if b[3] <= top_y + 6:
            candidates.append((b[3], txt))
    candidates.sort(key=lambda item: item[0], reverse=True)
    nearest = [txt for _, txt in candidates[:2]][::-1]
    return " | ".join(nearest)[:220]


def extract_table_chunks(
    pdf_path: str,
    source: str,
    category: str,
    ingested_at: str,
    rows_per_chunk: int = 10,
) -> List[Document]:
    chunks: List[Document] = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return chunks
    for page in doc:
        try:
            tabs = page.find_tables()
            tables = tabs.tables if tabs else None
        except Exception:
            tables = None
        if not tables:
            continue
        for t in tables:
            try:
                rows = t.extract()
            except Exception:
                continue
            if not rows or len(rows) < 2:
                continue
            context_head = _nearest_heading_above(page, t.bbox)
            cleaned_rows = [[" ".join((c or "").split()) for c in row] for row in rows]

            # Multi-row headers (e.g. "Crop | Crop Year" then "2021-22 | 2022-23 | ..."):
            # rows with an empty first cell right after the first row belong to the header.
            n_header = 1
            while n_header < min(3, len(cleaned_rows) - 1) and not cleaned_rows[n_header][0]:
                n_header += 1

            def to_line(row):
                # keep empty cells as "-" so every value stays under its own column
                return " | ".join(c or "-" for c in row) if any(row) else ""

            header_line = "\n".join(filter(None, map(to_line, cleaned_rows[:n_header])))
            data_lines: List[str] = list(filter(None, map(to_line, cleaned_rows[n_header:])))

            if not data_lines:
                continue

            for start in range(0, len(data_lines), rows_per_chunk):
                batch = data_lines[start : start + rows_per_chunk]
                body = "\n".join([header_line] + batch) if header_line else "\n".join(batch)
                if len(body.strip()) < 30:
                    continue
                text = f"TABLE ({context_head})\n{body}" if context_head else f"TABLE\n{body}"
                chunks.append(
                    Document(
                        page_content=normalise(text),
                        metadata={
                            "source": source,
                            "category": category,
                            "page": page.number + 1,
                            "is_table": True,
                            "ingested_at": ingested_at,
                        },
                    )
                )
    doc.close()
    return chunks


def _build_chunks_for_file(file_path: str, fname: str, category: str, splitter: SemanticChunker, ingested_at: str) -> List[Document]:
    documents: List[Document] = []
    for doc in PyMuPDFLoader(file_path).load():
        doc.page_content = normalise(doc.page_content)
        doc.metadata["source"] = fname
        doc.metadata["category"] = category
        doc.metadata["ingested_at"] = ingested_at
        documents.append(doc)

    table_chunks = extract_table_chunks(file_path, fname, category, ingested_at)
    text_chunks = splitter.split_documents(documents)

    def is_table_remnant(c: Document) -> bool:
        text = c.page_content
        if len(text) < 200:
            return False
        pipes = text.count("|") + text.count("\t")
        return pipes / max(len(text.splitlines()), 1) > 4

    filtered = [c for c in text_chunks if not is_table_remnant(c)]
    filtered.extend(table_chunks)
    return filtered


def _discover_pdfs(data_dir: str) -> Dict[str, Dict[str, str]]:
    discovered: Dict[str, Dict[str, str]] = {}
    for root, _dirs, files in os.walk(data_dir):
        rel_root = os.path.relpath(root, data_dir)
        if rel_root == "." or rel_root.startswith("uploads"):
            continue
        top_folder = rel_root.split(os.sep)[0]
        if top_folder not in VALID_CORPUS_CATEGORIES:
            continue
        for fname in sorted(files):
            if not fname.lower().endswith(".pdf"):
                continue
            full_path = os.path.join(root, fname)
            key = f"{top_folder}/{fname}"
            discovered[key] = {"fname": fname, "category": top_folder, "path": full_path}
    return discovered


def main(full_rebuild: bool = False) -> None:
    init_db()
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    discovered = _discover_pdfs(DATA_DIR)
    prev_sources = {} if full_rebuild else get_corpus_sources()

    existing_chunks: List[Document] = []
    if not full_rebuild and os.path.exists(CHUNKS_PATH):
        with open(CHUNKS_PATH, "rb") as f:
            existing_chunks = pickle.load(f)

    changed_or_new_keys: List[str] = []
    removed_keys = [k for k in prev_sources if k not in discovered]

    for key, info in discovered.items():
        sha = compute_file_sha256(info["path"])
        mtime = os.path.getmtime(info["path"])
        old = prev_sources.get(key)
        if not old or old.get("sha256") != sha or float(old.get("mtime_epoch", 0)) != mtime:
            changed_or_new_keys.append(key)

    if not full_rebuild and not changed_or_new_keys and not removed_keys and os.path.exists(FAISS_DIR):
        print("Corpus is up to date; no stale or modified PDFs detected.")
        return

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90,
        min_chunk_size=400,
    )

    dirty_fnames = {discovered[k]["fname"] for k in changed_or_new_keys} | {
        prev_sources[k]["filename"] for k in removed_keys if k in prev_sources
    }

    retained_chunks = [
        c for c in existing_chunks
        if not full_rebuild and c.metadata.get("source") not in dirty_fnames
    ]

    newly_built: List[Document] = []
    for key in changed_or_new_keys:
        info = discovered[key]
        print(f"Ingesting updated/new PDF: {key}…")
        file_chunks = _build_chunks_for_file(info["path"], info["fname"], info["category"], splitter, ingested_at)
        newly_built.extend(file_chunks)
        upsert_corpus_source(
            source_key=key,
            filename=info["fname"],
            category=info["category"],
            file_path=info["path"],
            sha256=compute_file_sha256(info["path"]),
            mtime_epoch=os.path.getmtime(info["path"]),
            chunk_count=len(file_chunks),
            status="active",
        )

    for key in removed_keys:
        old = prev_sources[key]
        upsert_corpus_source(
            source_key=key,
            filename=old["filename"],
            category=old["category"],
            file_path=old["file_path"],
            sha256=old["sha256"],
            mtime_epoch=float(old["mtime_epoch"]),
            chunk_count=0,
            status="removed",
        )

    final_chunks = retained_chunks + newly_built
    print(f"Total active chunks: {len(final_chunks)} (retained={len(retained_chunks)}, rebuilt={len(newly_built)})")

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(final_chunks, f)

    vectorstore = FAISS.from_documents(final_chunks, embeddings)
    vectorstore.save_local(FAISS_DIR)

    Path(MANIFEST_PATH).write_text(
        json.dumps(
            {
                "last_run": ingested_at,
                "total_chunks": len(final_chunks),
                "rebuilt_sources": changed_or_new_keys,
                "removed_sources": removed_keys,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved FAISS index to '{FAISS_DIR}' and manifest to '{MANIFEST_PATH}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental & full AgriAssist corpus ingestion")
    parser.add_argument("--full", action="store_true", help="Force full re-chunking and re-embedding")
    args = parser.parse_args()
    main(full_rebuild=args.full)
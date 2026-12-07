# AgriAssist: Agricultural RAG Assistant

A retrieval-augmented assistant for Indian agriculture. It answers questions from a corpus of ICAR, NABARD and state-advisory PDFs, with page-level citations, and combines them with live weather and mandi (market) prices. It runs fully locally with Ollama.

**Status: research prototype. Do not rely on dosage, price or statistics figures without checking the cited page** (see Evaluation and Known limitations).

## Features
- Hybrid retrieval (FAISS + BM25) with cross-encoder reranking
- LangGraph pipeline: router, retrieval and tools, answer generation, grounding critic, one corrective retry, refusal when unsupported
- Live tools: OpenWeather, AGMARKNET mandi prices (data.gov.in), IP geolocation
- Location priority: place named in the query, then sidebar state/district, then IP default
- Chat with PDF upload (per-chat index), crop-leaf image classifier (ViT) and voice input (faster-whisper)
- Multilingual replies: English, Hindi, Telugu, Hinglish, Tinglish
- Streamlit UI: login (salted PBKDF2 hashes), past chats, mandi price explorer, retrieval/critic inspector
- Tracing with Arize Phoenix; evaluation with RAGAS and custom scripts

## Architecture
```
User (text / voice / PDF / image)
        |
   Router (Qwen2.5-7B): in-domain? standalone question, up to 3 sub-queries
        |
   +----+-------------------+
   | KB sub-queries         | live sub-queries
   | FAISS + BM25 (0.6/0.4) | weather / mandi APIs
   | cross-encoder rerank   |
   +----+-------------------+
        |
   Generator (Gemma2-9B): answer only from context, cite [file, page]
        |
   Critic (rag-critic, threshold 0.7)
        |-- approved --> answer
        |-- rejected --> planner: rewrite / switch category / strict / abstain -> retry once -> else refuse
```

## Tech stack
Python, Streamlit, LangChain, LangGraph, Ollama (qwen2.5:7b-instruct, gemma2:9b, nomic-embed-text), FAISS, rank_bm25, sentence-transformers, PyMuPDF, SQLite, RAGAS, Arize Phoenix, Docker Compose.

## Run it
Requirements: Docker, about 16 GB RAM (an NVIDIA GPU is optional but recommended).

```bash
cp .env.example .env          # add OPENWEATHER_API_KEY and DATA_GOV_IN_API_KEY
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:7b-instruct
docker compose exec ollama ollama pull gemma2:9b
docker compose exec ollama ollama pull nomic-embed-text
# put PDFs in data/<category>/ (crop_manuals, machinery_tech, economics_policy, generic_knowledge)
docker compose exec rag-app python ingest.py --full
```
Open http://localhost:8501. The GPU block in `docker-compose.yaml` can be removed on CPU-only machines.

## Evaluation
30 hand-written questions (`gold_questions_new.json`): 28 answerable, 2 that should be refused. Single run, local models.

| Measure | Result |
|---|---|
| Answered or refused as expected | 21/30 (70%), slightly overstated because one "does not contain" answer counted as a pass |
| Answerable questions fully correct (manual check) | 8 of 28 |
| Partly right / wrong / refused | 7 / 3 / 10 |
| RAGAS faithfulness / context recall (answered questions only) | 0.89 / 0.83 |
| Retrieval recall@5 / @10 (key terms in top-k chunks) | 64% / 79-82% |

Key finding: RAGAS faithfulness measures support by the retrieved text, not correctness. A wrong answer can score 1.0.

## Known limitations
- **Tables:** PyMuPDF table extraction merges rows and columns in wide statistical tables. The MSP question returned the 2023-24 value instead of 2024-25.
- The grounding critic approved some wrong answers and rejected some answerable ones.
- The router wrongly refuses some questions as out-of-domain.
- Results vary between runs.
- The critic is skipped when a live tool is called.
- The same model generates and judges answers.
- Historical mandi backfill added no rows within the chosen date window.

## Project layout
`app.py` UI, `rag_pipeline.py` pipeline, `ingest.py` indexing, `evaluation.py` / `evaluate_retrieval.py` / `diagnose_fails.py` / `check_answers.py` evaluation, `*_tool.py` live tools, `mandi_scheduler.py` price storage, `pages/` extra Streamlit pages.

## Data
Source PDFs are not included. Use public ICAR, NABARD and government documents and respect their licences.

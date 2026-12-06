import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Dedicated lightweight JSON router/planner vs. multilingual answer generator
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "qwen2.5:7b-instruct")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma2:9b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama3.1:8b")

# Crop Doctor vision classifier (public PlantVillage ViT checkpoint)
CROP_DOCTOR_MODEL = os.getenv("CROP_DOCTOR_MODEL", "wambugu71/crop_leaf_diseases_vit")

FAISS_DIR = "faiss_index"
CHUNKS_PATH = "chunks.pkl"
DATA_DIR = "data"
MANIFEST_PATH = os.path.join(DATA_DIR, "corpus_manifest.json")

# CRAG bounds
MAX_GRADE_RETRIES = 1
MAX_CRITIC_RETRIES = 1
MAX_TOTAL_LLM_CALLS = 6

# Base & dynamic k bounds
TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "18"))
TOP_K_BM25 = int(os.getenv("TOP_K_BM25", "18"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "6"))

# Sliding-window chat memory
SLIDING_WINDOW_TURNS = int(os.getenv("SLIDING_WINDOW_TURNS", "4"))
SUMMARIZE_TRIGGER_MESSAGES = int(os.getenv("SUMMARIZE_TRIGGER_MESSAGES", "10"))

# HyDE & API keys (loaded from environment / .env)
USE_HYDE = os.getenv("USE_HYDE", "1") == "1"
HYDE_DOCS = 1

DATA_GOV_IN_API_KEY = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()
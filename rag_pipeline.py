import base64
import pickle
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict
import torch
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from rag_critic import RAGCritic

from config import (
    CHUNKS_PATH,
    EMBED_MODEL,
    FAISS_DIR,
    LLM_MODEL,
    MAX_CRITIC_RETRIES,
    MAX_GRADE_RETRIES,
    MAX_TOTAL_LLM_CALLS,
    OLLAMA_BASE_URL,
    ROUTER_MODEL,
    SLIDING_WINDOW_TURNS,
    SUMMARIZE_TRIGGER_MESSAGES,
    TOP_K_BM25,
    TOP_K_DENSE,
    TOP_K_RERANK,
    USE_HYDE,
)
from db import (
    get_conversation_summary,
    get_messages,
    list_user_uploads,
    update_conversation_summary,
)
from disease_tool import diagnose_image
from geo_tool import get_user_location
from market_tool import get_market_prices
from tracing import init_tracing
from weather_tool import get_current_weather

init_tracing()

REFUSAL_TEXT = "I don't have enough information in my knowledge base."
GROUNDING_THRESHOLD = 0.7
MAX_CONTEXT_CHARS = 18000  # leaves room in an 8192-token window for prompt and answer

STATE_CAPITALS = {
    "andhra pradesh": "Amaravati",
    "telangana": "Hyderabad",
    "karnataka": "Bengaluru",
    "tamil nadu": "Chennai",
    "maharashtra": "Mumbai",
    "punjab": "Chandigarh",
    "haryana": "Chandigarh",
    "uttar pradesh": "Lucknow",
    "madhya pradesh": "Bhopal",
    "rajasthan": "Jaipur",
    "gujarat": "Gandhinagar",
    "odisha": "Bhubaneswar",
    "west bengal": "Kolkata",
    "bihar": "Patna",
    "assam": "Guwahati",
    "kerala": "Thiruvananthapuram",
}

VALID_TARGETS = {
    "crop_manuals",
    "machinery_tech",
    "economics_policy",
    "generic_knowledge",
    "user_upload",
    "market",
    "weather",
}

BANNED_QUERY_TOKENS = VALID_TARGETS | {
    "location",
    "my area",
    "my areas",
    "local agriculture officer",
    "disease",
    "what is this disease",
    "what is this disease?",
}

_CHITCHAT_PATTERNS = re.compile(
    r"^(hi|hello|hey|namaste|vanakkam|namaskaram|thanks|thank you|dhanyavad|ok|okay|bye|goodbye|see you|exit|quit)[!.?\s]*$",
    re.I,
)

# ============================================================
# SHARED INFRASTRUCTURE
# ============================================================
embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)
vectorstore = FAISS.load_local(FAISS_DIR, embeddings, allow_dangerous_deserialization=True)

with open(CHUNKS_PATH, "rb") as f:
    _chunks = pickle.load(f)

dense_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K_DENSE})
bm25_retriever = BM25Retriever.from_documents(_chunks)
bm25_retriever.k = TOP_K_BM25
hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, bm25_retriever],
    weights=[0.6, 0.4],
)
_device = "cuda" if torch.cuda.is_available() else "cpu"
_cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                                         model_kwargs={"device": _device})
reranker = CrossEncoderReranker(model=_cross_encoder, top_n=TOP_K_RERANK)

router_llm = ChatOllama(model=ROUTER_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.0, num_ctx=8192)
llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.1, num_ctx=8192, num_predict=1536)

_USER_INDEX_CACHE: Dict[str, FAISS] = {}
_CACHED_DEFAULT_LOCATION: Optional[str] = None

_CACHE_TTL_SECONDS = 900
_MAX_CACHE_ENTRIES = 256
_RETRIEVAL_CACHE: Dict[tuple, tuple[float, List[Document]]] = {}
_RESPONSE_CACHE: Dict[tuple, tuple[float, Dict[str, Any]]] = {}

_critic_llm = ChatOllama(
    model=ROUTER_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.0,
    format="json",
    num_ctx=8192,
)


def _critic_llm_fn(system_prompt: str, user_prompt: str) -> str:
    return _critic_llm.invoke([("system", system_prompt), ("user", user_prompt)]).content


_true_critic = RAGCritic(
    provider="custom",
    custom_llm=_critic_llm_fn,
    threshold=GROUNDING_THRESHOLD,
)


def _normalize_display_page(meta: Dict[str, Any], is_upload: bool) -> Any:
    """Return a 1-based page number. Table chunks are stored 1-based; PyMuPDFLoader text chunks are 0-based."""
    raw_page = meta.get("page", "?")
    if isinstance(raw_page, str) and raw_page.isdigit():
        raw_page = int(raw_page)
    if not isinstance(raw_page, int):
        return raw_page
    return raw_page if meta.get("is_table") else raw_page + 1


def _normalize_cache_key_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _cache_get(cache: Dict[tuple, tuple[float, Any]], key: tuple) -> Optional[Any]:
    entry = cache.get(key)
    if not entry:
        return None
    ts, val = entry
    if (time.time() - ts) > _CACHE_TTL_SECONDS:
        cache.pop(key, None)
        return None
    return val


def _cache_put(cache: Dict[tuple, tuple[float, Any]], key: tuple, val: Any) -> None:
    if len(cache) >= _MAX_CACHE_ENTRIES:
        oldest_key = min(cache.items(), key=lambda kv: kv[1][0])[0]
        cache.pop(oldest_key, None)
    cache[key] = (time.time(), val)


def _resolve_ip_location() -> str:
    global _CACHED_DEFAULT_LOCATION
    if _CACHED_DEFAULT_LOCATION is not None:
        return _CACHED_DEFAULT_LOCATION
    resolved = ""
    try:
        loc = str(get_user_location.invoke({}) or "").strip()
        if "located in " in loc:
            resolved = loc.split("located in ", 1)[1].split(".")[0].strip()
        elif loc:
            resolved = loc
    except Exception:
        resolved = ""
    _CACHED_DEFAULT_LOCATION = resolved or "Hyderabad, Telangana"
    return _CACHED_DEFAULT_LOCATION


def _resolve_active_location(
    override_state: Optional[str] = None,
    override_district: Optional[str] = None,
) -> str:
    st_clean = (override_state or "").strip()
    dist_clean = (override_district or "").strip()
    if st_clean and dist_clean:
        return f"{dist_clean}, {st_clean}"
    if dist_clean:
        return dist_clean
    if st_clean:
        return st_clean
    return _resolve_ip_location()


def _match_chitchat_reply(text: str, style: str) -> Optional[str]:
    clean = (text or "").strip()
    if not clean or not _CHITCHAT_PATTERNS.match(clean):
        return None
    low = clean.lower()
    is_bye = any(w in low for w in ("bye", "goodbye", "see you", "exit", "quit"))
    is_thanks = any(w in low for w in ("thank", "dhanyavad"))

    if is_bye:
        return {
            "tinglish": "Sare, malli eppudaina panta gurinchi question unte adagandi. Happy farming!",
            "hinglish": "Theek hai, jab bhi fasal ya kheti se juda koi sawal ho zaroor poochiye. Shubhkamnayein!",
            "telugu": "సరే, మళ్లీ ఎప్పుడైనా పంటల గురించి సందేహం ఉంటే అడగండి. శుభం!",
            "hindi": "ठीक है, जब भी खेती या फसल से जुड़ा कोई सवाल हो ज़रूर पूछें। शुभकामनाएँ!",
        }.get(style, "Goodbye! Feel free to reach out anytime you have questions about crops, weather, or farming.")

    if is_thanks:
        return {
            "tinglish": "Welcome! Inka emaina panta, mandulu, leda weather gurinchi kavali ante adagandi.",
            "hinglish": "Swagat hai! Agar fasal, khad, ya mausam ke baare mein aur kuch poochhna ho to bataiye.",
        }.get(style, "You're welcome! Let me know if you need help with any crop, pest, or weather question.")

    return "Hello! Ask me anything about crops, varieties, pest/disease management, or weather—or attach a PDF or crop photo."


# ============================================================
# USER UPLOAD INDEXING & REHYDRATION
# ============================================================
def index_user_pdf(scope_key: str, pdf_path: str, filename: str) -> int:
    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=180)
    chunks = splitter.split_documents(pages)
    for c in chunks:
        c.metadata["source"] = filename
        c.metadata["category"] = "user_upload"
        c.metadata["doc_scope"] = "user_upload"
        c.metadata["zero_indexed"] = True
    if not chunks:
        return 0

    if scope_key in _USER_INDEX_CACHE:
        _USER_INDEX_CACHE[scope_key].add_documents(chunks)
    else:
        _USER_INDEX_CACHE[scope_key] = FAISS.from_documents(chunks, embeddings)
    return len(chunks)


def _ensure_user_index_loaded(
    scope_key: Optional[str],
    user_id: str,
    conversation_id: str,
) -> Optional[FAISS]:
    if not scope_key:
        return None
    if scope_key in _USER_INDEX_CACHE:
        return _USER_INDEX_CACHE[scope_key]

    try:
        stored_files = list_user_uploads(user_id, conversation_id)
    except Exception:
        stored_files = []

    for item in reversed(stored_files):
        fname = item.get("filename") or "uploaded.pdf"
        stored_path = item.get("stored_path") or ""
        if stored_path and Path(stored_path).is_file():
            index_user_pdf(scope_key, stored_path, fname)

    return _USER_INDEX_CACHE.get(scope_key)


# ============================================================
# SLIDING WINDOW + ROLLING SUMMARY MEMORY
# ============================================================
_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    "Update the agricultural conversation summary concisely using the prior summary and older messages.\n"
    "Preserve specific details: crops, varieties, pest/disease symptoms, dosages, states/cities, and user preferences.\n"
    "Prior Summary:\n{prior_summary}\n\n"
    "Older Messages to Fold In:\n{older_lines}\n\n"
    "Updated Summary:"
)


def _build_sliding_window_history(
    conversation_id: Optional[str],
    chat_history: Optional[List[Any]],
    max_turns: int = SLIDING_WINDOW_TURNS,
) -> str:
    if conversation_id:
        all_msgs = get_messages(conversation_id)
        prior_summary, through_rowid = get_conversation_summary(conversation_id)
        window_size = max_turns * 2

        unsummarized_old = (
            [
                m for m in all_msgs[:-window_size]
                if int(m.get("rowid", 0)) > through_rowid
            ]
            if len(all_msgs) > window_size
            else []
        )

        if len(unsummarized_old) >= SUMMARIZE_TRIGGER_MESSAGES:
            older_text = "\n".join(
                f"{m['role'].upper()}: {str(m['content'])[:300]}" for m in unsummarized_old
            )
            try:
                new_summary = (
                    _SUMMARY_PROMPT
                    | router_llm
                    | StrOutputParser()
                ).invoke({"prior_summary": prior_summary or "None", "older_lines": older_text}).strip()
                max_rid = max(int(m.get("rowid", 0)) for m in unsummarized_old)
                update_conversation_summary(conversation_id, new_summary, max_rid)
                prior_summary = new_summary
            except Exception as e:
                print(f"[Memory] rolling summary skipped: {e}")

        recent_msgs = all_msgs[-window_size:] if all_msgs else []
        recent_block = (
            "\n".join(f"{str(m['role']).upper()}: {str(m['content'])[:350]}" for m in recent_msgs)
            or "None"
        )

        parts: List[str] = []
        if prior_summary:
            parts.append(f"[Earlier Conversation Summary]\n{prior_summary}")
        parts.append(f"[Recent Sliding Window (last {max_turns} turns)]\n{recent_block}")
        return "\n\n".join(parts)

    if not chat_history:
        return "None"
    recent = chat_history[-(max_turns * 2):]
    lines = [
        f"{str(item[0] if isinstance(item, (list, tuple)) else item.get('role', 'user')).upper()}: "
        f"{str(item[1] if isinstance(item, (list, tuple)) else item.get('content', ''))[:350]}"
        for item in recent
        if isinstance(item, (list, tuple, dict))
    ]
    return "\n".join(lines) if lines else "None"


# ============================================================
# LANGUAGE / SCRIPT STYLE DETECTION (WITH EXPLICIT OVERRIDES)
# ============================================================
_TELUGU_MARKERS = {
    "panta", "pantalu", "nela", "varsham", "maru", "mandulu", "viluva", "dhara",
    "aaku", "aku", "veru", "rogu", "tegul", "chettu", "chetlaku", "ekaram",
    "bhumi", "neeru", "vithanalu", "kura", "mirchi", "vari", "prathi", "cheppandi",
    "ela", "enti", "ekkada", "eppudu", "undhi", "undi", "cheyali", "kavali", "chudandi",
}
_HINGLISH_MARKERS = {
    "kya", "kaise", "kitna", "kitni", "kahan", "kab", "fasal", "kheti", "kisan",
    "mandi", "bhav", "daam", "khad", "dawai", "paani", "baarish", "beej", "zameen",
    "batao", "bataiye", "chahiye", "hai", "hain", "mein", "aur", "ke", "ki", "ka", "se", "ko", "hame", "hum",
}


def detect_language_style(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return "english"
    low = raw.lower()

    if re.search(r"\b(in english|english mein|english me|text english|engish)\b", low):
        return "english"
    if re.search(r"\b(in hindi|hindi mein|hindi me|hindi mei)\b", low) and not re.search(r"\b(hinglish|roman)\b", low):
        return "hindi"
    if re.search(r"\b(in hinglish|hinglish mein|hinglish me)\b", low):
        return "hinglish"
    if re.search(r"\b(in telugu|telugu lo|telugu script)\b", low):
        return "telugu"
    if re.search(r"\b(in tinglish|tinglish lo)\b", low):
        return "tinglish"

    if re.search(r"[\u0c00-\u0c7f]", raw):
        return "telugu"
    if re.search(r"[\u0900-\u097f]", raw):
        return "hindi"

    words = {w.lower() for w in re.findall(r"[A-Za-z]+", raw)}
    te_hits = len(words & _TELUGU_MARKERS)
    hi_hits = len(words & _HINGLISH_MARKERS)

    if te_hits >= 2 and te_hits >= hi_hits:
        return "tinglish"
    if hi_hits >= 2 and hi_hits > te_hits:
        return "hinglish"
    if te_hits == 1 and hi_hits == 0:
        return "tinglish"
    if hi_hits == 1 and te_hits == 0:
        return "hinglish"
    return "english"


# ============================================================
# STATE & SCHEMAS
# ============================================================
class RAGState(TypedDict):
    question: str
    standalone_question: str
    response_style: str
    chat_history_text: str
    user_location: str
    override_state: str
    override_district: str
    user_scope_key: Optional[str]
    has_user_uploads: bool
    image_context: str
    image_status: str
    image_search_terms: str
    is_in_domain: bool
    sub_queries: List[Any]
    documents: List[Document]
    tool_results: List[str]
    draft: str
    follow_ups: List[str]
    critic_result: Any
    corrective_attempts: int
    corrective_next: str
    strict_extractive: bool
    broaden_retrieval: bool
    llm_calls: int
    trace: List[Any]


class SubQuery(BaseModel):
    query: str = Field(
        description="Concrete ENGLISH search phrase (3-12 words) with domain keywords. Always write in English for retrieval."
    )
    target: str = Field(
        description="Must be one of: 'crop_manuals', 'machinery_tech', 'economics_policy', "
                    "'generic_knowledge', 'user_upload', 'weather', 'market'"
    )
    commodity: str = Field(default="", description="Optional crop name if relevant")
    state: str = Field(default="", description="Explicit state only if mentioned by the user")
    city: str = Field(
        default="",
        description="Explicit city/district only if mentioned by the user; otherwise leave blank to use active location",
    )


class QueryPlan(BaseModel):
    is_in_domain: bool = Field(
        description="Default True. False only if the question clearly has nothing to do with farming or rural development."
    )
    standalone_question: str = Field(
        description="Standalone ENGLISH question prioritizing the current question and using chat history only when needed"
    )
    sub_queries: List[SubQuery]


class GroundedResponse(BaseModel):
    answer: str = Field(
        description="Complete, well-structured, concise answer matching requested response_style, using ONLY provided context/live data "
                    "and inline [source, p.page] citations. Do not cut off lists or explanations early."
    )
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="2 short follow-up questions in the same response_style grounded in context/live data",
    )


class CorrectiveDecision(BaseModel):
    action: Literal["rewrite_query", "switch_target", "strict_extractive", "abstain"] = Field(
        description="Best single corrective action to fix low grounding or empty retrieval."
    )
    revised_query: str = Field(
        default="",
        description="Sharper English search query (4-14 words) if action is rewrite_query or switch_target.",
    )
    revised_target: str = Field(
        default="",
        description="Target category ('crop_manuals', 'machinery_tech', 'economics_policy', 'generic_knowledge', 'user_upload') if action is switch_target.",
    )
    reason: str = Field(
        default="",
        description="Brief 1-sentence reason explaining what failed and how this correction addresses it.",
    )


# ============================================================
# STRUCTURED DECOMPOSITION + DETERMINISTIC REPAIR GUARD
# ============================================================
DECOMPOSE_PROMPT = ChatPromptTemplate.from_template(
    "You are a schema-strict agricultural query router. The CURRENT User Question is the primary source of intent.\n\n"
    "RULES:\n"
    "1. Set 'is_in_domain':\n"
    "   - Default to True. Questions about NABARD or unit costs, loans and subsidies, MSP, agricultural statistics, "
    "ICAR or CIAE reports and projections, AI or machinery research for farming, horticulture, livestock, dairy, "
    "fisheries, beekeeping, irrigation and storage are ALL in domain, even if they mention a state, year or population.\n"
    "   - Set to False ONLY when the question clearly has nothing to do with farming or rural development "
    "(for example sports, films, or writing a poem).\n"
    "   - Set to True when the question involves farming, crops, inputs/spraying, soil/water, livestock, machinery, policy, or farm weather.\n"
    "2. Focus primarily on the CURRENT User Question. Use Recent Chat History ONLY for unresolved pronouns or follow-ups.\n"
    "3. Location handling:\n"
    "   - The user's active location is '{user_location}' (selected state: '{override_state}', selected district: '{override_district}').\n"
    "   - If the user explicitly names another city/district/state in the prompt, put that in 'city'/'state'.\n"
    "   - Otherwise leave 'city' and 'state' empty so the selected state/district or IP default is used cleanly.\n"
    "4. Always write standalone_question and sub_query 'query' in clear ENGLISH.\n"
    "5. Allowed targets: 'crop_manuals' (use for crop varieties, sowing, fertilizers, pests/diseases), "
    "'machinery_tech', 'economics_policy', 'generic_knowledge', 'user_upload' (only if Has User Uploads is true), "
    "'weather', 'market' (use for current mandi/market prices or commodity rates).\n"
    "6. When a question asks about planting, sowing, spraying, or field operations today/given weather, include BOTH a 'weather' sub-query AND a 'crop_manuals' sub-query with crop sowing/transplanting/spraying conditions (temperature, rainfall, moisture).\n"
    "7. Each sub-query's 'query' must be a natural descriptive English search phrase (3-12 words), never a bare category name.\n\n"
    "Recent Chat History (reference ONLY for unresolved pronouns/follow-ups):\n{history}\n\n"
    "User Active Location: {user_location}\n"
    "Selected State: {override_state}\n"
    "Selected District: {override_district}\n"
    "Image Search Terms: {image_terms}\n"
    "Has User Uploads: {has_uploads}\n"
    "CURRENT User Question: {question}"
)


def _clean_val(v: Any) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("none", "null", "nan", "unknown") else s


def _parse_crop_doctor_output(raw: str) -> tuple[str, str]:
    status = ""
    search_terms = ""
    for line in (raw or "").splitlines():
        if line.startswith("STATUS:"):
            status = line.split(":", 1)[1].strip()
        elif line.startswith("SEARCH_TERMS:"):
            search_terms = line.split(":", 1)[1].strip()
    return status, search_terms


def _repair_sub_queries(
    raw_list: List[Dict[str, Any]],
    standalone: str,
    has_uploads: bool,
    image_terms: str,
) -> List[Dict[str, Any]]:
    repaired: List[Dict[str, Any]] = []
    seen_pairs = set()

    for sq in raw_list[:3]:
        target = _clean_val(sq.get("target")).lower()
        if target not in VALID_TARGETS:
            target = "user_upload" if has_uploads else "crop_manuals"

        query = _clean_val(sq.get("query"))
        commodity = _clean_val(sq.get("commodity"))
        state = _clean_val(sq.get("state"))
        city = _clean_val(sq.get("city"))

        if query.lower() in ("location", "user location", "my location", "my area"):
            continue

        if target == "weather":
            if not query or query.lower() in BANNED_QUERY_TOKENS:
                query = f"current weather conditions {city}".strip()
        else:
            if (not query) or (query.lower() in BANNED_QUERY_TOKENS) or len(query.split()) < 2:
                if image_terms:
                    query = f"{image_terms} symptoms control management"
                else:
                    query = standalone

        sig = (target, query.lower(), commodity.lower(), state.lower(), city.lower())
        if sig in seen_pairs:
            continue
        seen_pairs.add(sig)
        repaired.append({
            "query": query,
            "target": target,
            "commodity": commodity,
            "state": state,
            "city": city,
        })

    if has_uploads and not any(r["target"] == "user_upload" for r in repaired):
        repaired.insert(0, {
            "query": standalone,
            "target": "user_upload",
            "commodity": "",
            "state": "",
            "city": "",
        })

    if image_terms and not any(r["target"] == "crop_manuals" for r in repaired):
        repaired.insert(0, {
            "query": f"{image_terms} disease symptoms and control measures",
            "target": "crop_manuals",
            "commodity": "",
            "state": "",
            "city": "",
        })

    if not repaired:
        fallback_q = f"{image_terms} disease management" if image_terms else standalone
        repaired = [{
            "query": fallback_q,
            "target": "user_upload" if has_uploads else "crop_manuals",
            "commodity": "",
            "state": "",
            "city": "",
        }]

    return repaired[:3]


def decompose_query(state: RAGState):
    structured_router = router_llm.with_structured_output(QueryPlan)
    image_terms = state.get("image_search_terms", "")
    has_uploads = state.get("has_user_uploads", False)
    raw_q = state["question"]

    try:
        plan = structured_router.invoke(
            DECOMPOSE_PROMPT.format_messages(
                history=state.get("chat_history_text", "None"),
                user_location=state.get("user_location", ""),
                override_state=state.get("override_state", ""),
                override_district=state.get("override_district", ""),
                image_terms=image_terms or "None",
                has_uploads=has_uploads,
                question=raw_q,
            )
        )
        in_domain = bool(plan.is_in_domain) or bool(image_terms) or has_uploads
        if not in_domain:
            return {
                "is_in_domain": False,
                "standalone_question": _clean_val(plan.standalone_question) or raw_q,
                "sub_queries": [],
                "draft": REFUSAL_TEXT,
                "follow_ups": [],
                "llm_calls": state["llm_calls"] + 1,
                "trace": state["trace"] + [("decompose_out_of_domain", raw_q)],
            }

        standalone = _clean_val(plan.standalone_question) or raw_q
        if image_terms and image_terms.lower() not in standalone.lower():
            standalone = f"{standalone} ({image_terms})"
        sub_queries = _repair_sub_queries(
            [sq.model_dump() for sq in plan.sub_queries],
            standalone=standalone,
            has_uploads=has_uploads,
            image_terms=image_terms,
        )
    except Exception:
        standalone = f"{raw_q} ({image_terms})" if image_terms else raw_q
        sub_queries = _repair_sub_queries(
            [], standalone=standalone, has_uploads=has_uploads, image_terms=image_terms
        )

    return {
        "is_in_domain": True,
        "standalone_question": standalone,
        "sub_queries": sub_queries,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + [("decompose", standalone, sub_queries)],
    }


def route_after_decompose(state: RAGState) -> str:
    return "retrieve_execute" if state.get("is_in_domain", True) else END


# ============================================================
# DYNAMIC K + RETRIEVE + TOOL EXECUTION
# ============================================================
def _compute_dynamic_k(query: str, target: str, broaden: bool, num_subqueries: int) -> tuple[int, int, int]:
    has_variety_or_code = bool(re.search(r"\b[A-Z]{2,5}\s*\d+\b", query))
    has_dosage_terms = bool(
        re.search(r"\b(kg|ha|acre|ppm|ml|g/l|spray|dose|dosage|spacing|seed rate)\b", query.lower())
    )

    if broaden:
        return max(TOP_K_DENSE, 24), max(TOP_K_BM25, 24), max(TOP_K_RERANK, 8)
    if target == "user_upload":
        return 8, 8, 5
    if has_variety_or_code or has_dosage_terms:
        return 10, 10, 5
    if num_subqueries >= 3 or len(query.split()) > 14:
        return 20, 20, 7
    return TOP_K_DENSE, TOP_K_BM25, TOP_K_RERANK


def _hyde_document(question: str) -> str:
    try:
        hyde_prompt = ChatPromptTemplate.from_template(
            "Write a short factual paragraph (4-5 sentences) answering the agricultural question "
            "with typical Indian extension terms, doses, or symptoms.\n\nQuestion: {q}"
        )
        return (hyde_prompt | router_llm | StrOutputParser()).invoke({"q": question})
    except Exception:
        return question


def _doc_key(d: Document) -> tuple:
    return (d.metadata.get("source"), d.metadata.get("page"), d.page_content)


def _interleave_groups(groups: List[List[Document]], limit: int) -> List[Document]:
    """Take the best chunk of every sub-query first, then the second best, and so on."""
    seen, merged = set(), []
    for rank in range(max((len(g) for g in groups), default=0)):
        for group in groups:
            if rank < len(group) and _doc_key(group[rank]) not in seen:
                seen.add(_doc_key(group[rank]))
                merged.append(group[rank])
    return merged[:limit]


def _fit_context_budget(docs: List[Document], max_chars: int = MAX_CONTEXT_CHARS) -> List[Document]:
    """Keep whole chunks, in priority order, that fit the budget (always at least one)."""
    kept, used = [], 0
    for d in docs:
        size = len(d.page_content)
        if not kept or used + size <= max_chars:
            kept.append(d)
            used += size
    return kept


def retrieve_and_execute(state: RAGState):
    queries = state.get("sub_queries", [])
    broaden = state.get("broaden_retrieval", False)
    scope_key = state.get("user_scope_key") or ""
    parts = scope_key.split(":", 1)
    uid_part = parts[0] if len(parts) == 2 else "farmer_01"
    cid_part = parts[1] if len(parts) == 2 else "default"

    has_override = bool((state.get("override_state") or "").strip() or (state.get("override_district") or "").strip())
    ip_loc = _resolve_ip_location()
    active_loc = state.get("user_location") or _resolve_active_location(
        state.get("override_state"), state.get("override_district")
    )

    kb_groups: List[List[Document]] = []
    upload_docs: List[Document] = []
    tool_results: List[str] = []

    user_store = _ensure_user_index_loaded(scope_key, uid_part, cid_part)
    max_rerank_n = TOP_K_RERANK

    for sq in queries:
        q = sq.get("query") or state.get("standalone_question") or state["question"]
        target = sq.get("target", "crop_manuals")
        dense_k, bm25_k, rerank_n = _compute_dynamic_k(q, target, broaden, len(queries))
        max_rerank_n = max(max_rerank_n, rerank_n)

        if target == "user_upload" and user_store is not None:
            upload_docs.extend(user_store.similarity_search(q, k=min(dense_k, 6)))
            continue

        if target in ["crop_manuals", "machinery_tech", "economics_policy", "generic_knowledge"]:
            ret_cache_key = (
                target,
                _normalize_cache_key_text(q),
                _normalize_cache_key_text(active_loc),
                bool(broaden),
                max_rerank_n,
            )
            cached_kb = (
                None
                if (user_store is not None or state.get("image_search_terms"))
                else _cache_get(_RETRIEVAL_CACHE, ret_cache_key)
            )

            if cached_kb is not None:
                kb_groups.append(list(cached_kb))
            else:
                bm25_local = BM25Retriever.from_documents(_chunks)
                bm25_local.k = bm25_k

                if broaden:
                    dense_ret = vectorstore.as_retriever(search_kwargs={"k": dense_k})
                    ret = EnsembleRetriever(retrievers=[dense_ret, bm25_local], weights=[0.6, 0.4])
                    docs = ret.invoke(q)
                    if USE_HYDE:
                        docs.extend(ret.invoke(_hyde_document(q)))
                else:
                    filtered_dense = vectorstore.as_retriever(
                        search_kwargs={"k": dense_k, "filter": {"category": target}}
                    )
                    filtered_hybrid = EnsembleRetriever(
                        retrievers=[filtered_dense, bm25_local],
                        weights=[0.6, 0.4],
                    )
                    docs = filtered_hybrid.invoke(q)
                    if USE_HYDE and (broaden or state.get("image_search_terms")):
                        docs.extend(filtered_hybrid.invoke(_hyde_document(q)))

                unique_cat_docs = list({_doc_key(d): d for d in docs}.values())
                local_reranker = CrossEncoderReranker(model=_cross_encoder, top_n=max_rerank_n)
                reranked_cat_docs = local_reranker.compress_documents(unique_cat_docs, q) if unique_cat_docs else []

                if user_store is None and not state.get("image_search_terms"):
                    _cache_put(_RETRIEVAL_CACHE, ret_cache_key, reranked_cat_docs)
                kb_groups.append(list(reranked_cat_docs))

            if user_store is not None:
                upload_docs.extend(user_store.similarity_search(q, k=3))

        elif target == "weather":
            sq_city = _clean_val(sq.get("city", ""))
            sq_state = _clean_val(sq.get("state", ""))
            override_district = _clean_val(state.get("override_district", ""))
            override_state = _clean_val(state.get("override_state", ""))
            note = ""
            if sq_city:
                city_arg, state_arg = sq_city, sq_state
            elif sq_state:
                city_arg, state_arg = STATE_CAPITALS.get(sq_state.lower(), sq_state), sq_state
                note = f" - state-level request, showing {city_arg}"
            elif override_district:
                city_arg, state_arg = override_district, override_state
            elif has_override:
                city_arg, state_arg = STATE_CAPITALS.get(override_state.lower(), override_state), override_state
                note = f" - no district selected, showing {city_arg}"
            else:
                ip_parts = [p.strip() for p in ip_loc.split(",") if p.strip()]
                city_arg = ip_parts[0] if ip_parts else ip_loc
                state_arg = ip_parts[1] if len(ip_parts) > 1 else ""
            res = get_current_weather.invoke({"city": city_arg, "state": state_arg})
            tool_results.append(f"Weather Data ({city_arg}{note}): {res}")

        elif target == "market":
            comm = _clean_val(sq.get("commodity", "")) or q
            sq_state = _clean_val(sq.get("state", ""))
            sq_city = _clean_val(sq.get("city", ""))
            if sq_state or sq_city:
                st = sq_state
                ct = sq_city
            elif has_override:
                st = _clean_val(state.get("override_state", ""))
                ct = _clean_val(state.get("override_district", ""))
            else:
                ip_parts = [p.strip() for p in ip_loc.split(",") if p.strip()]
                ct = ip_parts[0] if ip_parts else ""
                st = ip_parts[1] if len(ip_parts) > 1 else ""
            m_res = get_market_prices.invoke({"commodity": comm, "state": st, "city": ct})
            tool_results.append(f"Market Data ({comm}, {ct or st or active_loc}): {m_res}")

    unique_upload_docs = list({_doc_key(d): d for d in upload_docs}.values())
    reranked_kb_docs = _interleave_groups(kb_groups, max(max_rerank_n, 3 * len(kb_groups)))

    prioritized_uploads = unique_upload_docs[:3]
    seen_keys = {_doc_key(d) for d in prioritized_uploads}
    final_docs = _fit_context_budget(
        prioritized_uploads + [d for d in reranked_kb_docs if _doc_key(d) not in seen_keys]
    )

    return {
        "documents": final_docs,
        "tool_results": tool_results,
        "broaden_retrieval": False,
        "trace": state["trace"] + [
            (
                "retrieve_execute",
                [(sq.get("target"), sq.get("query")) for sq in queries],
                len(final_docs),
                tool_results,
                broaden,
                max_rerank_n,
            )
        ],
    }


# ============================================================
# GENERATE (MULTILINGUAL + LOCATION-AWARE + STRICT EXTRACTIVE)
# ============================================================
_STYLE_RULES = {
    "english": "Write the response in clear English.",
    "telugu": "Write the response in natural Telugu script (తెలుగు), keeping [filename, p.page] citations clear.",
    "tinglish": "Write the response in Tinglish (Telugu words written in English/Roman script), matching the user's style while keeping numbers, units, and [filename, p.page] citations clear.",
    "hinglish": "Write the response in Hinglish (Hindi words written in English/Roman script), matching the user's style while keeping numbers, units, and [filename, p.page] citations clear.",
    "hindi": "Write the response in clear Hindi (Devanagari script), keeping [filename, p.page] citations clear.",
}

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "You are AgriLLM, a structured, reliable agricultural assistant.\n"
    "Answer ONLY using the provided Context and Live Data. Do not bring in outside facts.\n"
    "{strict_rule}"
    "User Active Location: {user_location} (apply this regional context unless the user explicitly asked about another place).\n"
    "Refusal Rule:\n"
    "- ONLY if BOTH Context has no relevant info AND Live Data is 'No live data requested.' (or shows an error), set answer to EXACTLY:\n"
    "\"{refusal}\"\n"
    "- If Weather Data or Market Data IS present in Live Data, DO NOT output the refusal sentence. Always report the live tool data (markets, min/max/modal prices, arrival date, or current weather) clearly, and combine with relevant guidance from Context when helpful.\n"
    "Conflict & Regional Rule:\n"
    "- If sources give different dosages, units (e.g., per acre vs. per hectare), or regional recommendations, mention the differing figures/regions with their [filename, p.page] citations instead of silently picking just one.\n"
    "Language & Style Instruction: {style_instruction}\n"
    "Format answer clearly with short headings/bullets where helpful, and cite sources inline as [filename, p.page].\n"
    "Special Image Rule:\n"
    "- If Crop Doctor shows STATUS: OK, present the detected crop & predicted condition first, then summarize matching management steps from Context, and advise confirming with a local agriculture officer.\n"
    "- If Crop Doctor shows STATUS: LOW_CONFIDENCE, say first that the image diagnosis is uncertain, do not state a disease as confirmed, do not give any pesticide or fungicide dose, and ask for a clear close-up of a single leaf.\n"
    "- If Crop Doctor shows STATUS: ERROR, UNAVAILABLE or NO_IMAGE, say the image could not be analysed.\n"
    "Provide 2 short follow_up_questions in the same requested style.\n\n"
    "Context:\n{context}\n\n"
    "Live Data:\n{tool_data}\n\n"
    "Question: {question}"
)


def generate(state: RAGState):
    context_blocks: List[str] = []
    for d in state["documents"]:
        src = d.metadata.get("source", "unknown")
        is_upload = d.metadata.get("category") == "user_upload"
        page = _normalize_display_page(d.metadata, is_upload=is_upload)
        origin = "Uploaded PDF" if is_upload else "Manual"
        page_label = f"p.{page}" if page not in ("N/A", "?", None, "") else "doc"
        context_blocks.append(f"[{origin}: {src}, {page_label}] {d.page_content}")

    context = "\n\n".join(context_blocks) if context_blocks else "No document context found."

    live_parts: List[str] = []
    if state.get("image_context"):
        live_parts.append(f"Crop Doctor Output:\n{state['image_context']}")
    if state.get("tool_results"):
        live_parts.append("\n".join(state["tool_results"]))
    tool_data = "\n\n".join(live_parts) if live_parts else "No live data requested."

    q_text = state.get("standalone_question") or state["question"]
    style_key = state.get("response_style") or "english"
    style_instruction = _STYLE_RULES.get(style_key, _STYLE_RULES["english"])
    strict_rule = (
        "STRICT EXTRACTIVE RETRY: Every single sentence and number MUST come verbatim or directly from Context above; "
        "omit any detail not explicitly stated in Context.\n"
        if state.get("strict_extractive")
        else ""
    )

    structured_llm = llm.with_structured_output(GroundedResponse)
    try:
        parsed = structured_llm.invoke(
            ANSWER_PROMPT.format_messages(
                refusal=REFUSAL_TEXT,
                strict_rule=strict_rule,
                user_location=state.get("user_location", ""),
                style_instruction=style_instruction,
                context=context,
                tool_data=tool_data,
                question=q_text,
            )
        )
        draft = parsed.answer.strip()
        follow_ups = [fq.strip() for fq in parsed.follow_up_questions if fq.strip()][:2]
    except Exception:
        raw = (
            ChatPromptTemplate.from_template(
                "Answer ONLY using Context and Live Data. {strict_rule}{style_instruction} Cite [filename, p.page]. "
                "If absent, reply EXACTLY: \"{refusal}\"\n\n"
                "Context:\n{context}\n\nLive Data:\n{tool_data}\n\nQuestion: {question}\n\nAnswer:"
            )
            | llm
            | StrOutputParser()
        ).invoke({
            "strict_rule": strict_rule,
            "style_instruction": style_instruction,
            "refusal": REFUSAL_TEXT,
            "context": context,
            "tool_data": tool_data,
            "question": q_text,
        })
        draft = raw.strip()
        follow_ups = []

    return {
        "draft": draft,
        "follow_ups": follow_ups,
        "strict_extractive": False,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + [("generate", style_key, draft[:200])],
    }


# ============================================================
# CRITIC + LLM-GUIDED CORRECTIVE PLANNER
# ============================================================
def grounding_score(draft: str, documents: list) -> float:
    if not documents:
        return 0.0
    corpus = " ".join(d.page_content.lower() for d in documents)
    corpus_tokens = set(re.findall(r"[^\W_]+", corpus, flags=re.UNICODE))
    sentences = [
        s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", draft)
        if len(s.strip()) > 20
    ]
    if not sentences:
        return 1.0
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "have",
        "recommended", "should", "apply", "using", "when", "crop",
    }
    supported = 0
    for s in sentences:
        toks = [
            t for t in re.findall(r"[^\W_]+", s.lower(), flags=re.UNICODE)
            if len(t) > 2 and t not in stopwords
        ]
        if not toks:
            supported += 1
            continue
        overlap = sum(1 for t in toks if t in corpus_tokens)
        if overlap / len(toks) >= 0.45:
            supported += 1
    return supported / len(sentences)


class CriticResult:
    def __init__(self, status: str, grounding_score: float):
        self.status = status
        self.grounding_score = grounding_score
        self.reasons = f"{grounding_score:.2f} entailment"
        self.unsupported_count: int = 0
        self.claim_details: List[Any] = []


def run_critic(state: RAGState):
    if state.get("tool_results") or state.get("image_context"):
        return {
            "critic_result": None,
            "llm_calls": state["llm_calls"],
            "trace": state["trace"] + [("critic", "SKIPPED_LIVE_OR_IMAGE_DATA")],
        }

    if state.get("draft", "").strip() == REFUSAL_TEXT:
        return {
            "critic_result": None,
            "llm_calls": state["llm_calls"],
            "trace": state["trace"] + [("critic", "APPROVED_REFUSAL")],
        }

    if not state.get("documents"):
        return {
            "critic_result": "FAILED_NO_DOCS",
            "llm_calls": state["llm_calls"],
            "trace": state["trace"] + [("critic", "FAILED_NO_DOCS")],
        }

    try:
        chunks = [d.page_content for d in state["documents"]]
        rc = _true_critic.evaluate(state["draft"], chunks)
        score = float(rc.grounding_score)
        unsupported = int(getattr(rc, "ungrounded_claims", 0)) + int(
            getattr(rc, "contradicted_claims", 0)
        )
        claim_details = getattr(rc, "claims", []) or []
    except Exception as e:
        print(f"CRITIC ERROR, unicode/lexical fallback: {e}")
        score = grounding_score(state["draft"], state["documents"])
        unsupported = 0
        claim_details = []

    status = "APPROVED" if score >= GROUNDING_THRESHOLD else "REJECTED_LOW_SUPPORT"
    res = CriticResult(status=status, grounding_score=score)
    res.unsupported_count = unsupported
    res.claim_details = claim_details

    return {
        "critic_result": res,
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + [("critic", f"{status} ({score:.2f})")],
    }


CORRECTIVE_PROMPT = ChatPromptTemplate.from_template(
    "You are an active Corrective RAG (CRAG) planner for an agricultural assistant.\n"
    "The initial answer failed grounding or retrieval returned no matching documents.\n"
    "Inspect the question, critic status, current sub-queries, and retrieved snippets, then choose ONE action:\n"
    "- 'rewrite_query': retrieval missed key crop, variety, chemical, or policy terms; provide a sharper English search query.\n"
    "- 'switch_target': wrong knowledge-base category was searched; pick from crop_manuals, machinery_tech, economics_policy, generic_knowledge, or user_upload (only if Has User Uploads is true).\n"
    "- 'strict_extractive': retrieved snippets DO contain relevant facts, but the draft included unsupported claims; regenerate strictly from Context.\n"
    "- 'abstain': the question is out of scope or snippets clearly do not contain the answer; abstain immediately.\n\n"
    "Question: {question}\n"
    "Critic Status: {critic_status}\n"
    "Has User Uploads: {has_uploads}\n"
    "Current Sub-Queries: {sub_queries}\n"
    "Retrieved Snippets:\n{snippets}"
)


def plan_correction(state: RAGState):
    cr = state.get("critic_result")
    critic_status = cr if isinstance(cr, str) else f"{getattr(cr, 'status', 'REJECTED')} ({getattr(cr, 'reasons', '')})"
    docs = state.get("documents", [])
    snippets = (
        "\n".join(
            f"- [{d.metadata.get('source', '?')} p.{d.metadata.get('page', '?')} | {d.metadata.get('category', '?')}] "
            f"{d.page_content[:220]}"
            for d in docs[:4]
        )
        or "None (0 documents retrieved)"
    )

    planner = router_llm.with_structured_output(CorrectiveDecision)
    try:
        decision = planner.invoke(
            CORRECTIVE_PROMPT.format_messages(
                question=state.get("standalone_question") or state["question"],
                critic_status=critic_status,
                has_uploads=state.get("has_user_uploads", False),
                sub_queries=state.get("sub_queries", []),
                snippets=snippets,
            )
        )
        action = decision.action
        revised_query = _clean_val(decision.revised_query)
        revised_target = _clean_val(decision.revised_target).lower()
        reason = _clean_val(decision.reason) or "Corrective adjustment applied."
    except Exception:
        action = "rewrite_query" if docs else "abstain"
        revised_query = state.get("standalone_question") or state["question"]
        revised_target = ""
        reason = "Fallback corrective action."

    if action == "abstain":
        return {
            "draft": REFUSAL_TEXT,
            "follow_ups": [],
            "corrective_attempts": state.get("corrective_attempts", 0) + 1,
            "corrective_next": "done",
            "llm_calls": state["llm_calls"] + 1,
            "trace": state["trace"] + [("corrective", "abstain", reason)],
        }

    if action == "strict_extractive" and docs:
        return {
            "strict_extractive": True,
            "corrective_attempts": state.get("corrective_attempts", 0) + 1,
            "corrective_next": "generate",
            "llm_calls": state["llm_calls"] + 1,
            "trace": state["trace"] + [("corrective", "strict_extractive", reason)],
        }

    all_sqs = list(state.get("sub_queries") or [])
    # revise the first knowledge-base sub-query, never a weather or market one
    idx = next((i for i, sq in enumerate(all_sqs) if sq.get("target") not in ("weather", "market")), 0)
    current_sq = all_sqs[idx] if all_sqs else {}
    new_target = (
        revised_target
        if (action == "switch_target" and revised_target in VALID_TARGETS)
        else current_sq.get("target", "crop_manuals")
    )
    if new_target == "user_upload" and not state.get("has_user_uploads"):
        new_target = "crop_manuals"

    new_query = revised_query or current_sq.get("query") or state.get("standalone_question") or state["question"]
    revised_sq = {
        "query": new_query,
        "target": new_target,
        "commodity": current_sq.get("commodity", ""),
        "state": current_sq.get("state", ""),
        "city": current_sq.get("city", ""),
    }
    updated_sub_queries = all_sqs[:idx] + [revised_sq] + all_sqs[idx + 1:]

    return {
        "sub_queries": updated_sub_queries,
        "broaden_retrieval": True,
        "corrective_attempts": state.get("corrective_attempts", 0) + 1,
        "corrective_next": "retrieve_execute",
        "llm_calls": state["llm_calls"] + 1,
        "trace": state["trace"] + [("corrective", action, reason, new_target, new_query)],
    }


def route_after_critic(state: RAGState) -> str:
    cr = state.get("critic_result")
    if cr is None:
        return END
    if not isinstance(cr, str) and getattr(cr, "status", None) == "APPROVED":
        return END

    max_corr = max(MAX_CRITIC_RETRIES, MAX_GRADE_RETRIES, 1)
    if state.get("corrective_attempts", 0) < max_corr and state.get("llm_calls", 0) < MAX_TOTAL_LLM_CALLS:
        return "plan_correction"
    return END


def route_after_correction(state: RAGState) -> str:
    nxt = state.get("corrective_next", "done")
    if nxt == "retrieve_execute":
        return "retrieve_execute"
    if nxt == "generate":
        return "generate"
    return END


def analyze_crop_image(image_bytes: bytes, image_name: str = "upload.jpg") -> str:
    try:
        result = diagnose_image.invoke({
            "filename": image_name,
            "image_summary": "user-uploaded crop photo",
            "image_bytes_b64": base64.b64encode(image_bytes).decode(),
        })
        return str(result)
    except Exception as e:
        return f"STATUS: ERROR\nDETAIL: Crop Doctor error: {e}"


_AGENT_GRAPH = None


def _build_graph():
    g = StateGraph(RAGState)
    g.add_node("decompose_query", decompose_query)
    g.add_node("retrieve_execute", retrieve_and_execute)
    g.add_node("generate", generate)
    g.add_node("critic", run_critic)
    g.add_node("plan_correction", plan_correction)

    g.add_edge(START, "decompose_query")
    g.add_conditional_edges(
        "decompose_query",
        route_after_decompose,
        {"retrieve_execute": "retrieve_execute", END: END},
    )
    g.add_edge("retrieve_execute", "generate")
    g.add_edge("generate", "critic")
    g.add_conditional_edges(
        "critic",
        route_after_critic,
        {"plan_correction": "plan_correction", END: END},
    )
    g.add_conditional_edges(
        "plan_correction",
        route_after_correction,
        {"retrieve_execute": "retrieve_execute", "generate": "generate", END: END},
    )
    return g.compile()


def _get_graph():
    global _AGENT_GRAPH
    if _AGENT_GRAPH is None:
        _AGENT_GRAPH = _build_graph()
    return _AGENT_GRAPH


def run_agent(
    question: str,
    chat_history: Optional[List[Any]] = None,
    user_id: str = "farmer_01",
    conversation_id: str = "default",
    has_user_uploads: bool = False,
    image_bytes: Optional[bytes] = None,
    image_name: Optional[str] = None,
    override_state: Optional[str] = None,
    override_district: Optional[str] = None,
    location_override: Optional[str] = None,
) -> Dict[str, Any]:
    style = detect_language_style(question)

    if not image_bytes:
        chitchat = _match_chitchat_reply(question, style)
        if chitchat:
            return {
                "answer": chitchat,
                "grounding": None,
                "critic_checked": False,
                "fallback_used": False,
                "llm_calls": 0,
                "sources": [],
                "trace": [("chitchat_short_circuit", question.strip())],
                "follow_ups": [],
                "language_style": style,
            }

    image_context = ""
    image_status = ""
    image_terms = ""
    trace_steps: List[Any] = []

    if image_bytes:
        image_context = analyze_crop_image(image_bytes, image_name or "upload.jpg")
        image_status, image_terms = _parse_crop_doctor_output(image_context)
        trace_steps.append(("crop_doctor", image_name or "upload.jpg", image_status, image_terms or image_context[:140]))

    st_clean = (override_state or "").strip()
    dist_clean = (override_district or "").strip()
    if not st_clean and not dist_clean and (location_override or "").strip():
        loc_parts = [p.strip() for p in str(location_override).split(",") if p.strip()]
        if len(loc_parts) >= 2:
            dist_clean, st_clean = loc_parts[0], ", ".join(loc_parts[1:])
        elif len(loc_parts) == 1:
            dist_clean = loc_parts[0]

    active_loc = _resolve_active_location(st_clean, dist_clean)
    history_text = _build_sliding_window_history(conversation_id, chat_history)
    has_prior_context = bool(chat_history)

    can_cache_response = (
        not image_bytes
        and not has_user_uploads
        and not has_prior_context
        and not trace_steps
    )
    prelim_resp_key = (
        style,
        _normalize_cache_key_text(active_loc),
        _normalize_cache_key_text(question),
    )
    if can_cache_response:
        cached_raw = _cache_get(_RESPONSE_CACHE, prelim_resp_key)
        if cached_raw is not None:
            out_copy = dict(cached_raw)
            out_copy["trace"] = list(cached_raw.get("trace", [])) + [("response_cache_hit", question.strip())]
            return out_copy

    initial_state: RAGState = {
        "question": question,
        "standalone_question": "",
        "response_style": style,
        "chat_history_text": history_text,
        "user_location": active_loc,
        "override_state": st_clean,
        "override_district": dist_clean,
        "user_scope_key": f"{user_id}:{conversation_id}",
        "has_user_uploads": has_user_uploads,
        "image_context": image_context,
        "image_status": image_status,
        "image_search_terms": image_terms,
        "is_in_domain": True,
        "sub_queries": [],
        "documents": [],
        "tool_results": [],
        "draft": "",
        "follow_ups": [],
        "critic_result": None,
        "corrective_attempts": 0,
        "corrective_next": "done",
        "strict_extractive": False,
        "broaden_retrieval": False,
        "llm_calls": 0,
        "trace": trace_steps,
    }

    final = _get_graph().invoke(initial_state)
    cr = final.get("critic_result")
    grounding = cr.grounding_score if isinstance(cr, CriticResult) else None

    has_live_or_image = bool(final.get("tool_results") or final.get("image_context"))
    no_docs_after_retries = (
        (cr == "FAILED_NO_DOCS") or (not final.get("documents") and not has_live_or_image)
    ) and (final.get("draft", "").strip() != REFUSAL_TEXT)

    critic_checked = isinstance(cr, CriticResult)
    fallback_used = False

    final_answer = final.get("draft", "")
    final_follow_ups = final.get("follow_ups", [])
    trace_steps_final = list(final.get("trace", []))

    if isinstance(cr, CriticResult) and cr.status != "APPROVED":
        final_answer = REFUSAL_TEXT
        final_follow_ups = []
        fallback_used = True
        trace_steps_final.append(
            ("critic_enforced_refusal", f"score={cr.grounding_score:.2f} < {GROUNDING_THRESHOLD}")
        )
    elif no_docs_after_retries:
        final_answer = REFUSAL_TEXT
        final_follow_ups = []
        fallback_used = True
        trace_steps_final.append(("no_docs_enforced_refusal", "0 documents retrieved after retries"))

    sources = []
    for d in final.get("documents", []):
        is_upload = d.metadata.get("category") == "user_upload"
        sources.append({
            "file": d.metadata.get("source", "unknown"),
            "page": _normalize_display_page(d.metadata, is_upload=is_upload),
            "category": d.metadata.get("category", "unknown"),
            "ingested_at": d.metadata.get("ingested_at", ""),
            "preview": d.page_content[:400],
            "full_text": d.page_content,
        })

    output_payload: Dict[str, Any] = {
        "answer": final_answer,
        "grounding": grounding,
        "critic_checked": critic_checked,
        "fallback_used": fallback_used,
        "llm_calls": final.get("llm_calls", 0),
        "sources": sources,
        "trace": trace_steps_final,
        "follow_ups": final_follow_ups,
        "language_style": style,
    }

    if (
        can_cache_response
        and not final.get("tool_results")
        and output_payload["answer"].strip() != REFUSAL_TEXT
    ):
        _cache_put(_RESPONSE_CACHE, prelim_resp_key, output_payload)
        standalone_key = (
            style,
            _normalize_cache_key_text(active_loc),
            _normalize_cache_key_text(final.get("standalone_question") or question),
        )
        if standalone_key != prelim_resp_key:
            _cache_put(_RESPONSE_CACHE, standalone_key, output_payload)

    return output_payload
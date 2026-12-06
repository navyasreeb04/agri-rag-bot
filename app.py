import html
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import streamlit as st
from mandi_scheduler import ensure_mandi_scheduler_started
from rag_pipeline import index_user_pdf, run_agent
from stt_tool import transcribe_audio_bytes
from tracing import init_tracing
from db import (
    add_message,
    authenticate_user,
    create_conversation,
    find_empty_conversation,
    get_messages,
    init_db,
    list_conversations,
    list_user_uploads,
    maybe_set_conversation_title,
    prune_duplicate_empty_chats,
    save_user_upload,
    signup_user,
)
from rag_pipeline import index_user_pdf, run_agent
from stt_tool import transcribe_audio_bytes
from tracing import init_tracing

init_tracing()
init_db()
ensure_mandi_scheduler_started(hour=20, minute=30)
st.set_page_config(
    page_title="AgriAssist | Grounded Agricultural Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDIAN_STATES = [
    "Auto (IP Default)",
    "Andhra Pradesh",
    "Telangana",
    "Karnataka",
    "Tamil Nadu",
    "Maharashtra",
    "Punjab",
    "Haryana",
    "Uttar Pradesh",
    "Madhya Pradesh",
    "Rajasthan",
    "Gujarat",
    "Odisha",
    "West Bengal",
    "Bihar",
    "Assam",
    "Kerala",
]

premium_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --agri-green: #4f8067;
        --agri-green-soft: color-mix(in srgb, var(--agri-green) 12%, transparent);
        --agri-border: color-mix(in srgb, var(--text-color) 12%, transparent);
        --agri-surface: var(--secondary-background-color);
        --agri-radius: 18px;
    }

    .stApp {
        background:
            radial-gradient(
                ellipse at 8% 0%,
                color-mix(in srgb, var(--agri-green) 9%, transparent),
                transparent 42%
            ),
            var(--background-color);
        color: var(--text-color);
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stToolbar"] { right: 1rem; }

    h1, h2, h3,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2 {
        font-family: 'Manrope', sans-serif;
        letter-spacing: -0.035em;
    }

    .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 6rem; }

    .premium-header {
        position: relative; text-align: center;
        padding: 1.6rem 1rem 1.4rem; margin: 0 auto 1.4rem; max-width: 900px;
    }
    .premium-header .eyebrow {
        display: inline-flex; align-items: center; gap: .45rem;
        padding: .38rem .75rem; border: 1px solid var(--agri-border);
        border-radius: 999px; color: var(--text-color);
        background: var(--agri-surface); font-size: .76rem; font-weight: 600;
        letter-spacing: .06em; text-transform: uppercase;
    }
    .premium-header h1 {
        margin: .8rem 0 .4rem; font-size: clamp(2.4rem, 5vw, 3.5rem);
        line-height: 1.08; font-weight: 800; letter-spacing: -.065em;
        color: var(--text-color);
    }
    .premium-header h1 span { color: var(--agri-green); }
    .premium-header p {
        max-width: 680px; margin: 0 auto;
        color: color-mix(in srgb, var(--text-color) 68%, transparent);
        font-size: 1rem; line-height: 1.7;
    }

    [data-testid="stSidebar"] {
        background: var(--secondary-background-color);
        border-right: 1px solid var(--agri-border);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }
    [data-testid="stSidebar"] [data-testid="stButton"] button {
        border-radius: 12px; min-height: 2.65rem; text-align: left;
        transition: border-color .18s ease, transform .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        border-color: var(--agri-green); transform: translateY(-1px);
    }

    [data-testid="stChatMessage"] {
        border: 1px solid var(--agri-border);
        border-radius: var(--agri-radius);
        padding: 1.1rem 1.25rem; margin-bottom: .9rem;
        background: var(--agri-surface);
        box-shadow: 0 5px 20px color-mix(in srgb, var(--text-color) 3%, transparent);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--agri-green-soft);
        border-color: color-mix(in srgb, var(--agri-green) 28%, transparent);
    }
    [data-testid="stChatMessage"] p { line-height: 1.72; font-size: .98rem; }

    [data-testid="stChatInput"] {
        border: 1px solid color-mix(in srgb, var(--agri-green) 38%, var(--agri-border));
        border-radius: 20px; background: var(--agri-surface);
        box-shadow: 0 8px 28px color-mix(in srgb, var(--text-color) 5%, transparent);
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--agri-green);
        box-shadow: 0 0 0 3px color-mix(in srgb, var(--agri-green) 14%, transparent);
    }

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        border-radius: 12px; font-weight: 600;
        transition: transform .16s ease, box-shadow .16s ease;
    }
    [data-testid="stButton"] button[kind="primary"] {
        background: var(--agri-green); border-color: var(--agri-green); color: white;
    }
    [data-testid="stButton"] button:hover:not(:disabled) {
        transform: translateY(-1px);
        box-shadow: 0 5px 16px color-mix(in srgb, var(--agri-green) 15%, transparent);
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--agri-border); border-radius: 14px; background: var(--agri-surface);
    }
    [data-testid="stMetric"] {
        background: var(--agri-surface); border: 1px solid var(--agri-border);
        padding: .85rem 1rem; border-radius: 14px;
    }
    .source-chip {
        display: inline-block; padding: .25rem .65rem; margin: .15rem .25rem .15rem 0;
        border: 1px solid var(--agri-border); border-radius: 999px;
        background: var(--agri-green-soft); font-size: .8rem;
    }
    .att-badge {
        display: inline-block; padding: .2rem .55rem; margin: .25rem .25rem 0 0;
        border-radius: 8px; font-size: .78rem;
        border: 1px solid color-mix(in srgb, var(--agri-green) 35%, transparent);
        background: var(--agri-green-soft);
    }
</style>
"""
st.markdown(premium_css, unsafe_allow_html=True)

if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "pending_turn" not in st.session_state:
    st.session_state.pending_turn = None
if "loc_state" not in st.session_state:
    st.session_state.loc_state = "Auto (IP Default)"
if "loc_district" not in st.session_state:
    st.session_state.loc_district = ""


def _get_selected_state_and_district() -> Tuple[Optional[str], Optional[str]]:
    raw_state = (st.session_state.get("loc_state") or "").strip()
    raw_district = (st.session_state.get("loc_district") or "").strip()
    selected_state = None if (not raw_state or raw_state == "Auto (IP Default)") else raw_state
    selected_district = raw_district or None
    return selected_state, selected_district


def _grounding_status_label(grounding: Optional[float]) -> str:
    if grounding is None:
        return "Skipped"
    return "Approved" if grounding >= 0.7 else "Fallback"


def _reset_user_session_state(user_id: Optional[str]) -> None:
    st.session_state.auth_user = user_id
    st.session_state.conversation_id = None
    st.session_state.pending_turn = None
    st.session_state.is_generating = False
    st.session_state.pop("last_transcribed_audio_sig", None)
    st.session_state.pop("initialized_fresh_chat", None)


st.markdown(
    """
    <div class="premium-header">
        <div class="eyebrow">🌱 Grounded Agricultural Intelligence</div>
        <h1>Agri<span>Assist</span></h1>
        <p>
            Verified ICAR, extension &amp; policy RAG with live weather &amp; geo tools,
            page-level citations, multilingual support, and crop-image diagnostics.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOGIN / SIGNUP GATE
# ============================================================
if not st.session_state.get("auth_user"):
    _, center_col, _ = st.columns([1, 1.3, 1])
    with center_col:
        st.subheader("Sign In or Create an Account")
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

        with tab_login:
            with st.form("agrillm_login_form"):
                login_username = st.text_input("Username")
                login_password = st.text_input("Password", type="password")
                login_submit = st.form_submit_button("Login", type="primary", use_container_width=True)

            if login_submit:
                ok, uid_or_err = authenticate_user(login_username, login_password)
                if ok:
                    _reset_user_session_state(uid_or_err)
                    existing_empty = find_empty_conversation(uid_or_err)
                    prune_duplicate_empty_chats(uid_or_err, keep_id=existing_empty)
                    st.session_state.conversation_id = existing_empty
                    st.session_state.initialized_fresh_chat = True
                    st.rerun()
                else:
                    st.error(uid_or_err)

        with tab_signup:
            with st.form("agrillm_signup_form"):
                signup_username = st.text_input("Choose Username (min 3 chars)")
                signup_password = st.text_input("Choose Password (min 6 chars)", type="password")
                signup_confirm = st.text_input("Confirm Password", type="password")
                signup_submit = st.form_submit_button("Sign Up", type="primary", use_container_width=True)

            if signup_submit:
                if signup_password != signup_confirm:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = signup_user(signup_username, signup_password)
                    if ok:
                        st.success(f"{msg} Please switch to the **Login** tab to sign in.")
                    else:
                        st.error(msg)
    st.stop()


active_user: str = st.session_state.auth_user


def _init_fresh_session_chat(user_id: str) -> Optional[str]:
    existing_empty = find_empty_conversation(user_id)
    prune_duplicate_empty_chats(user_id, keep_id=existing_empty)
    return existing_empty


def _ensure_active_conversation(user_id: str, title_seed: str = "New Chat") -> str:
    cid = st.session_state.get("conversation_id")
    if cid:
        return cid
    existing = find_empty_conversation(user_id)
    if existing:
        st.session_state.conversation_id = existing
        return existing
    new_cid = create_conversation(user_id, "New Chat")
    if title_seed and title_seed != "New Chat":
        maybe_set_conversation_title(new_cid, title_seed)
    st.session_state.conversation_id = new_cid
    return new_cid


if "initialized_fresh_chat" not in st.session_state:
    st.session_state.conversation_id = _init_fresh_session_chat(active_user)
    st.session_state.initialized_fresh_chat = True

with st.sidebar:
    st.title("🌾 AgriAssist Workspace")
    st.caption(f"Signed in as **`{active_user}`**")

    if st.button("🚪 Log Out", use_container_width=True, disabled=st.session_state.is_generating):
        _reset_user_session_state(None)
        st.rerun()

    if st.button(
        "➕ New Chat",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.is_generating,
    ):
        existing_empty = find_empty_conversation(active_user)
        prune_duplicate_empty_chats(active_user, keep_id=existing_empty)
        st.session_state.conversation_id = existing_empty
        st.session_state.pending_turn = None
        st.session_state.is_generating = False
        st.rerun()

    st.divider()
    st.subheader("📍 Location Override")
    st.caption("Uses IP location when both State & District are unset; otherwise uses your selection.")
    st.selectbox(
        "State",
        options=INDIAN_STATES,
        key="loc_state",
        disabled=st.session_state.is_generating,
    )
    st.text_input(
        "District / City (optional)",
        placeholder="e.g., Guntur, Warangal",
        key="loc_district",
        disabled=st.session_state.is_generating,
    )

    st.divider()
    st.subheader("💬 Past Chats")

    convos = list_conversations(active_user)
    shown_empty_cid: Optional[str] = None
    for c in convos:
        cid = c["conversation_id"]
        msgs = get_messages(cid, user_id=active_user)
        is_empty = (c["title"] == "New Chat" and len(msgs) == 0)
        if is_empty:
            if shown_empty_cid is not None and cid != st.session_state.get("conversation_id"):
                continue
            shown_empty_cid = cid

        label = f"{c['title']}  \n`{c['updated_at'][:16].replace('T', ' ')}`"
        is_current = cid == st.session_state.get("conversation_id")
        if st.button(
            label,
            key=f"conv_{cid}",
            use_container_width=True,
            disabled=st.session_state.is_generating,
            type="secondary" if not is_current else "primary",
        ):
            st.session_state.conversation_id = cid
            st.rerun()

    active_cid = st.session_state.get("conversation_id")
    user_docs = list_user_uploads(active_user, active_cid) if active_cid else []
    if user_docs:
        st.divider()
        st.caption("Active PDFs in this chat:")
        for doc in user_docs:
            st.caption(f"• {doc['filename']} ({doc['chunk_count']} chunks)")

    st.session_state["return_conversation_id"] = st.session_state.get("conversation_id")
    st.page_link(
        "pages/inspector.py",
        label="🔍 Open Retrieval & Critic Inspector",
        disabled=st.session_state.is_generating,
    )
    st.page_link(
        "pages/market_dashboard.py",
        label="📊 Mandi Price Explorer",
        disabled=st.session_state.is_generating,
    )
    st.divider()
    dev_mode = st.toggle(
        "🛠️ Enable RAGVue Tracing",
        value=True,
        help="Show live metrics, trace, and sources.",
        disabled=st.session_state.is_generating,
    )

messages: List[Dict[str, Any]] = get_messages(active_cid, user_id=active_user) if active_cid else []
pending: Optional[Dict[str, Any]] = st.session_state.pending_turn

for idx, m in enumerate(messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        meta = m.get("meta") or {}

        if meta.get("attachments"):
            badges = "".join(
                f"<span class='att-badge'>📎 {html.escape(str(att_name))}</span>"
                for att_name in meta["attachments"]
            )
            st.markdown(badges, unsafe_allow_html=True)

        if m["role"] == "assistant" and meta.get("sources"):
            chips = [
                f"<span class='source-chip'>📄 {html.escape(str(s.get('file', 'unknown')))} · p.{html.escape(str(s.get('page', '?')))}</span>"
                for s in meta["sources"][:6]
            ]
            st.markdown(" ".join(chips), unsafe_allow_html=True)
            with st.expander("📚 View retrieved passages"):
                for i, src in enumerate(meta["sources"]):
                    passage = src.get("full_text") or src.get("preview") or ""
                    st.markdown(f"**{i+1}. {src['file']} (p.{src['page']})** · `{src['category']}`")
                    st.markdown(f"> {passage[:800]}")

        if m["role"] == "assistant" and meta.get("follow_ups") and not st.session_state.is_generating:
            st.caption("Suggested follow-ups:")
            fcols = st.columns(len(meta["follow_ups"]))
            for f_i, fq in enumerate(meta["follow_ups"]):
                if fcols[f_i].button(fq, key=f"fup_{active_cid}_{idx}_{f_i}"):
                    st.session_state["queued_prompt"] = fq
                    st.rerun()

        if m["role"] == "assistant" and dev_mode and meta:
            with st.expander("🛠️ RAGVue Metrics & Trace", expanded=False):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(
                    "Grounding",
                    f"{meta['grounding']:.2f}" if meta.get("grounding") is not None else "Skipped",
                )
                c2.metric("LLM Calls", meta.get("llm_calls", 0))
                c3.metric("Docs", len(meta.get("sources", [])))
                c4.metric("Status", _grounding_status_label(meta.get("grounding")))
                st.write("---")
                st.write("**Execution Trace:**")
                for step in meta.get("trace", []):
                    st.info(f"**{str(step[0]).upper()}**: {step[1:]}")

if st.session_state.is_generating and pending:
    with st.chat_message("user"):
        st.markdown(pending["question"])
        if pending.get("attachment_names"):
            badges = "".join(
                f"<span class='att-badge'>📎 {html.escape(str(n))}</span>"
                for n in pending["attachment_names"]
            )
            st.markdown(badges, unsafe_allow_html=True)

    with st.chat_message("assistant"):
        with st.status("Running Crop Doctor / CRAG pipeline (send locked until finished)...", expanded=True) as status_box:
            st.write("Prioritizing current prompt, attachments, and grounding checks...")
            cid_run = _ensure_active_conversation(active_user, pending["question"])
            scope_key_run = f"{active_user}:{cid_run}"

            new_pdf_names: List[str] = []
            for pdf_item in pending.get("new_pdfs", []):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(pdf_item["bytes"])
                    tmp_path = tmp.name
                chunks_added = index_user_pdf(scope_key_run, tmp_path, pdf_item["name"])
                save_user_upload(active_user, cid_run, pdf_item["name"], pdf_item["bytes"], chunks_added)
                new_pdf_names.append(pdf_item["name"])

            has_uploads_now = len(list_user_uploads(active_user, cid_run)) > 0

            current_turn_has_fresh_media = bool(pending.get("image_bytes") or new_pdf_names)
            history_for_turn = (
                pending["history_pairs"][-2:]
                if (current_turn_has_fresh_media and pending.get("history_pairs"))
                else pending.get("history_pairs", [])
            )

            result = run_agent(
                question=pending["question"],
                chat_history=history_for_turn,
                user_id=active_user,
                conversation_id=cid_run,
                has_user_uploads=has_uploads_now,
                image_bytes=pending.get("image_bytes"),
                image_name=pending.get("image_name"),
                override_state=pending.get("override_state"),
                override_district=pending.get("override_district"),
            )
            status_box.update(label="Done", state="complete", expanded=False)

        meta = {
            "grounding": result["grounding"],
            "llm_calls": result["llm_calls"],
            "sources": result["sources"],
            "trace": result["trace"],
            "follow_ups": result["follow_ups"],
            "attachments": pending.get("attachment_names", []),
        }
        add_message(cid_run, "assistant", result["answer"], meta=meta)
        st.session_state.pending_turn = None
        st.session_state.is_generating = False
        st.rerun()

# ============================================================
# MIC (VOICE INPUT) + QUERY BAR WITH '+' ATTACHMENTS & SEND LOCK
# ============================================================
voice_audio = st.audio_input(
    "🎙️ Speak your question (English, Hindi, Telugu)",
    sample_rate=16000,
    disabled=st.session_state.is_generating,
    key=f"voice_input_{active_cid or 'fresh'}",
)

voice_prompt: Optional[str] = None
if voice_audio is not None and not st.session_state.is_generating:
    audio_bytes = voice_audio.getvalue()
    audio_sig = f"{len(audio_bytes)}:{hash(audio_bytes[:2048])}"
    if st.session_state.get("last_transcribed_audio_sig") != audio_sig:
        with st.spinner("Transcribing voice..."):
            spoken_text, _ = transcribe_audio_bytes(audio_bytes, suffix=".wav")
        st.session_state.last_transcribed_audio_sig = audio_sig
        if spoken_text:
            voice_prompt = spoken_text

queued_text: Optional[str] = st.session_state.pop("queued_prompt", None)

chat_input_kwargs: Dict[str, Any] = {
    "placeholder": (
        "Generating answer... you can still type here, send is locked until complete."
        if st.session_state.is_generating
        else "Ask in English, Telugu, Tinglish, or Hinglish — or use + to attach PDF / crop image..."
    ),
    "accept_file": "multiple",
    "file_type": ["pdf", "png", "jpg", "jpeg"],
    "key": "agrillm_chat_input",
}
try:
    submitted = st.chat_input(**chat_input_kwargs, submit_mode="disable")
except TypeError:
    submitted = st.chat_input(**chat_input_kwargs)


def _extract_submission(
    sub: Any, queued: Optional[str], voice_q: Optional[str]
) -> Optional[Tuple[str, List[Any]]]:
    if queued:
        return queued.strip(), []
    if voice_q:
        return voice_q.strip(), []
    if sub is None:
        return None
    if isinstance(sub, str):
        txt = sub.strip()
        return (txt, []) if txt else None
    txt = (getattr(sub, "text", None) or (sub.get("text") if isinstance(sub, dict) else "") or "").strip()
    files = list(getattr(sub, "files", None) or (sub.get("files") if isinstance(sub, dict) else None) or [])
    if not txt and not files:
        return None
    return txt or "Summarize and analyze the attached file/image.", files


extracted = _extract_submission(submitted, queued_text, voice_prompt)

if extracted and not st.session_state.is_generating:
    user_text, uploaded_files = extracted
    cid_now = _ensure_active_conversation(active_user, user_text)

    image_bytes: Optional[bytes] = None
    image_name: Optional[str] = None
    new_pdfs: List[Dict[str, Any]] = []
    attachment_names: List[str] = []

    for uf in uploaded_files:
        fname = uf.name
        fbytes = uf.getvalue()
        attachment_names.append(fname)
        lower = fname.lower()
        if lower.endswith(".pdf"):
            new_pdfs.append({"name": fname, "bytes": fbytes})
        elif lower.endswith((".png", ".jpg", ".jpeg")) and image_bytes is None:
            image_bytes = fbytes
            image_name = fname

    maybe_set_conversation_title(cid_now, user_text)
    add_message(
        cid_now,
        "user",
        user_text,
        meta={"attachments": attachment_names} if attachment_names else {},
    )

    sel_state, sel_district = _get_selected_state_and_district()
    history_pairs = [(msg["role"], msg["content"]) for msg in get_messages(cid_now, user_id=active_user)[:-1]]
    st.session_state.pending_turn = {
        "question": user_text,
        "history_pairs": history_pairs,
        "image_bytes": image_bytes,
        "image_name": image_name,
        "new_pdfs": new_pdfs,
        "attachment_names": attachment_names,
        "override_state": sel_state,
        "override_district": sel_district,
    }
    st.session_state.is_generating = True
    st.rerun()
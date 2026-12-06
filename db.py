

import hmac
import hashlib
import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DB_PATH = Path("data/agrillm.db")
UPLOADS_DIR = Path("data/uploads")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def _hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: Optional[str]) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    salt_hex, expected_hex = stored_hash.split("$", 1)
    computed = _hash_password(password, salt_hex=salt_hex).split("$", 1)[1]
    return hmac.compare_digest(computed, expected_hex)


def init_db() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE,
                password_hash TEXT,
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                summary_text TEXT NOT NULL DEFAULT '',
                summarized_through_rowid INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                meta_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_documents (
                doc_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                conversation_id TEXT REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS corpus_sources (
                source_key TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                file_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                mtime_epoch REAL NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                last_ingested_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            );
            """
        )
        user_cols = [r["name"] for r in conn.execute("PRAGMA table_info(users);").fetchall()]
        if "username" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN username TEXT;")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username ON users(username);")
        if "password_hash" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT;")

        conv_cols = [r["name"] for r in conn.execute("PRAGMA table_info(conversations);").fetchall()]
        if "summary_text" not in conv_cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN summary_text TEXT NOT NULL DEFAULT '';")
        if "summarized_through_rowid" not in conv_cols:
            conn.execute("ALTER TABLE conversations ADD COLUMN summarized_through_rowid INTEGER NOT NULL DEFAULT 0;")


def signup_user(username: str, password: str, display_name: Optional[str] = None) -> Tuple[bool, str]:
    init_db()
    clean_user = (username or "").strip().lower()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters."

    clean_name = (display_name or username or clean_user).strip()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE LOWER(username) = ? OR LOWER(user_id) = ?",
            (clean_user, clean_user),
        ).fetchone()
        if existing:
            return False, "That username already exists. Please log in instead."

        pw_hash = _hash_password(password)
        conn.execute(
            """
            INSERT INTO users (user_id, username, password_hash, display_name, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (clean_user, clean_user, pw_hash, clean_name, _now()),
        )
    return True, f"Account created for `{clean_user}`."


def authenticate_user(username: str, password: str) -> Tuple[bool, str]:
    init_db()
    clean_user = (username or "").strip().lower()
    if not clean_user or not password:
        return False, "Please enter both username and password."

    with get_conn() as conn:
        row = conn.execute(
            "SELECT user_id, password_hash FROM users WHERE LOWER(username) = ? OR LOWER(user_id) = ?",
            (clean_user, clean_user),
        ).fetchone()
        if not row or not _verify_password(password, row["password_hash"]):
            return False, "Invalid username or password."
        return True, row["user_id"]


def ensure_user(user_id: str, display_name: Optional[str] = None) -> None:
    clean_id = (user_id or "").strip() or "default_farmer"
    name = (display_name or clean_id).strip()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, username, display_name, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO NOTHING
            """,
            (clean_id, clean_id.lower(), name, _now()),
        )


def create_conversation(user_id: str, title: str = "New Chat") -> str:
    ensure_user(user_id)
    conv_id = str(uuid.uuid4())
    ts = _now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO conversations (conversation_id, user_id, title, summary_text, summarized_through_rowid, created_at, updated_at)
            VALUES (?, ?, ?, '', 0, ?, ?)
            """,
            (conv_id, user_id, title[:80], ts, ts),
        )
    return conv_id


def find_empty_conversation(user_id: str) -> Optional[str]:
    ensure_user(user_id)
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT c.conversation_id
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.conversation_id
            WHERE c.user_id = ? AND c.title = 'New Chat'
            GROUP BY c.conversation_id
            HAVING COUNT(m.message_id) = 0
            ORDER BY c.updated_at DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()
    return row["conversation_id"] if row else None


def prune_duplicate_empty_chats(user_id: str, keep_id: Optional[str] = None) -> None:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT c.conversation_id
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.conversation_id
            WHERE c.user_id = ? AND c.title = 'New Chat'
            GROUP BY c.conversation_id
            HAVING COUNT(m.message_id) = 0
            ORDER BY c.updated_at DESC
            """,
            (user_id,),
        ).fetchall()
        empty_ids = [r["conversation_id"] for r in rows]
        for idx, cid in enumerate(empty_ids):
            if cid == keep_id:
                continue
            if idx > 0 or keep_id is not None:
                conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (cid,))


def list_conversations(user_id: str) -> List[Dict[str, Any]]:
    ensure_user(user_id)
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT conversation_id, title, summary_text, summarized_through_rowid, created_at, updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
            """,
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_messages(conversation_id: str, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if user_id is not None:
            owner = conn.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
            if not owner:
                return []

        rows = conn.execute(
            """
            SELECT rowid, message_id, role, content, meta_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY rowid ASC
            """,
            (conversation_id,),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
        out.append(
            {
                "rowid": r["rowid"],
                "role": r["role"],
                "content": r["content"],
                "meta": meta,
                "created_at": r["created_at"],
            }
        )
    return out


def get_conversation_summary(conversation_id: str) -> tuple[str, int]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT summary_text, summarized_through_rowid FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
    if not row:
        return "", 0
    return row["summary_text"] or "", int(row["summarized_through_rowid"] or 0)


def update_conversation_summary(conversation_id: str, summary_text: str, through_rowid: int) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE conversations
            SET summary_text = ?, summarized_through_rowid = ?, updated_at = ?
            WHERE conversation_id = ?
            """,
            (summary_text.strip(), int(through_rowid), _now(), conversation_id),
        )


def add_message(
    conversation_id: str,
    role: str,
    content: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    ts = _now()
    msg_id = str(uuid.uuid4())
    meta_str = json.dumps(meta) if meta is not None else None
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO messages (message_id, conversation_id, role, content, meta_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (msg_id, conversation_id, role, content, meta_str, ts),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
            (ts, conversation_id),
        )


def maybe_set_conversation_title(conversation_id: str, first_query: str) -> None:
    cleaned = " ".join((first_query or "").strip().split())
    if not cleaned:
        return
    title = cleaned[:55] + ("…" if len(cleaned) > 55 else "")
    with get_conn() as conn:
        row = conn.execute(
            "SELECT title FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if row and row["title"] == "New Chat":
            conn.execute(
                "UPDATE conversations SET title = ? WHERE conversation_id = ?",
                (title, conversation_id),
            )


def save_user_upload(
    user_id: str,
    conversation_id: str,
    filename: str,
    file_bytes: bytes,
    chunk_count: int,
) -> str:
    ensure_user(user_id)
    safe_name = Path(filename).name
    target_dir = UPLOADS_DIR / user_id / conversation_id
    target_dir.mkdir(parents=True, exist_ok=True)
    doc_id = str(uuid.uuid4())
    stored_path = target_dir / f"{doc_id}_{safe_name}"
    stored_path.write_bytes(file_bytes)

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO user_documents (doc_id, user_id, conversation_id, filename, stored_path, chunk_count, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, user_id, conversation_id, safe_name, str(stored_path), chunk_count, _now()),
        )
    return str(stored_path)


def list_user_uploads(user_id: str, conversation_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT doc_id, filename, stored_path, chunk_count, uploaded_at
            FROM user_documents
            WHERE user_id = ? AND conversation_id = ?
            ORDER BY uploaded_at DESC
            """,
            (user_id, conversation_id),
        ).fetchall()
    return [dict(r) for r in rows]


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def upsert_corpus_source(
    source_key: str,
    filename: str,
    category: str,
    file_path: str,
    sha256: str,
    mtime_epoch: float,
    chunk_count: int,
    status: str = "active",
) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO corpus_sources
                (source_key, filename, category, file_path, sha256, mtime_epoch, chunk_count, last_ingested_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_key) DO UPDATE SET
                filename=excluded.filename,
                category=excluded.category,
                file_path=excluded.file_path,
                sha256=excluded.sha256,
                mtime_epoch=excluded.mtime_epoch,
                chunk_count=excluded.chunk_count,
                last_ingested_at=excluded.last_ingested_at,
                status=excluded.status
            """,
            (source_key, filename, category, file_path, sha256, mtime_epoch, chunk_count, _now(), status),
        )


def get_corpus_sources() -> Dict[str, Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM corpus_sources").fetchall()
    return {r["source_key"]: dict(r) for r in rows}

from datetime import datetime, timezone


def is_timestamp_stale(iso_ts: Optional[str], max_age_days: int = 30) -> bool:
    if not iso_ts:
        return True
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_days = (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0
        return age_days > max_age_days
    except Exception:
        return True
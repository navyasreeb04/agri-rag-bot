from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional
import requests

from config import DATA_DIR, DATA_GOV_IN_API_KEY

AGMARKNET_DAILY_RESOURCE = "9ef84268-d588-465a-a308-a864a43d0070"
AGMARKNET_HISTORY_RESOURCE = "35985678-0d79-46b4-9ed6-6f13308a1d24"

AGMARKNET_DAILY_URL = f"https://api.data.gov.in/resource/{AGMARKNET_DAILY_RESOURCE}"
AGMARKNET_HISTORY_URL = f"https://api.data.gov.in/resource/{AGMARKNET_HISTORY_RESOURCE}"

# Stored inside DATA_DIR so container restarts and --build commands never wipe it
MANDI_DB_PATH = Path(DATA_DIR) / "mandi_history.sqlite"

_HEADERS = {"User-Agent": "AgriAssist/1.0 (contact: agrilessist@example.com)"}
_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False


def get_mandi_conn() -> sqlite3.Connection:
    MANDI_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(MANDI_DB_PATH), timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_mandi_history_db() -> None:
    with get_mandi_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mandi_prices (
                arrival_date TEXT NOT NULL,
                state TEXT NOT NULL,
                district TEXT NOT NULL,
                market TEXT NOT NULL,
                commodity TEXT NOT NULL,
                variety TEXT NOT NULL DEFAULT '',
                grade TEXT NOT NULL DEFAULT '',
                min_price REAL,
                max_price REAL,
                modal_price REAL,
                synced_at TEXT NOT NULL,
                PRIMARY KEY (arrival_date, state, district, market, commodity, variety, grade)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mandi_date ON mandi_prices(arrival_date);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mandi_state_comm ON mandi_prices(state, commodity);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mandi_district ON mandi_prices(state, district);")


def _normalize_date(raw: Any) -> str:
    s = str(raw or "").strip()[:10]
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _to_float(val: Any) -> Optional[float]:
    if val is None or str(val).strip() in ("", "-", "NA", "N/A", "null", "None"):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def upsert_mandi_records(records: List[Dict[str, Any]]) -> int:
    if not records:
        return 0
    init_mandi_history_db()
    now_iso = datetime.now().isoformat(timespec="seconds")
    rows = []

    for r in records:
        dt = _normalize_date(r.get("arrival_date") or r.get("Arrival_Date"))
        state = str(r.get("state") or r.get("State") or "").strip()
        district = str(r.get("district") or r.get("District") or "").strip()
        market = str(r.get("market") or r.get("Market") or "").strip()
        commodity = str(r.get("commodity") or r.get("Commodity") or "").strip()
        variety = str(r.get("variety") or r.get("Variety") or "").strip()
        grade = str(r.get("grade") or r.get("Grade") or "").strip()

        if not (dt and state and commodity):
            continue

        min_p = _to_float(r.get("min_price") or r.get("Min_Price"))
        max_p = _to_float(r.get("max_price") or r.get("Max_Price"))
        modal_p = _to_float(r.get("modal_price") or r.get("Modal_Price"))
        if modal_p is None and min_p is None and max_p is None:
            continue

        rows.append((dt, state, district, market, commodity, variety, grade, min_p, max_p, modal_p, now_iso))

    if not rows:
        return 0

    with get_mandi_conn() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO mandi_prices
            (arrival_date, state, district, market, commodity, variety, grade, min_price, max_price, modal_price, synced_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def sync_mandi_snapshot(max_records: int = 3000, state: str = "", commodity: str = "") -> Dict[str, Any]:
    """Fetches latest daily records from data.gov.in and persists them into data/mandi_history.sqlite."""
    init_mandi_history_db()
    if not DATA_GOV_IN_API_KEY:
        return {"ok": False, "saved": 0, "error": "DATA_GOV_IN_API_KEY is missing in .env"}

    limit = 1000
    offset = 0
    saved = 0

    try:
        while offset < max_records:
            batch_limit = min(limit, max_records - offset)
            params: Dict[str, Any] = {
                "api-key": DATA_GOV_IN_API_KEY,
                "format": "json",
                "limit": batch_limit,
                "offset": offset,
            }
            if state:
                params["filters[state]"] = state
            if commodity:
                params["filters[commodity]"] = commodity

            resp = requests.get(AGMARKNET_DAILY_URL, params=params, headers=_HEADERS, timeout=25)
            resp.raise_for_status()
            batch = (resp.json() or {}).get("records", []) or []
            saved += upsert_mandi_records(batch)

            if len(batch) < batch_limit:
                break
            offset += batch_limit

        cutoff = (datetime.now() - timedelta(days=190)).strftime("%Y-%m-%d")
        with get_mandi_conn() as conn:
            conn.execute("DELETE FROM mandi_prices WHERE arrival_date < ?", (cutoff,))

        return {"ok": True, "saved": saved, "error": ""}
    except Exception as exc:
        return {"ok": False, "saved": saved, "error": str(exc)}


def backfill_agmarknet_history(
    days: int = 180,
    max_records: int = 8000,
    state: str = "",
    commodity: str = "",
) -> Dict[str, Any]:
    """One-off historical seed from the Agmarknet historical resource into data/mandi_history.sqlite."""
    init_mandi_history_db()
    if not DATA_GOV_IN_API_KEY:
        return {"ok": False, "saved": 0, "error": "DATA_GOV_IN_API_KEY is missing in .env"}

    cutoff_dt = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    limit = 1000
    offset = 0
    fetched = 0
    saved = 0

    try:
        while offset < max_records:
            batch_limit = min(limit, max_records - offset)
            params: Dict[str, Any] = {
                "api-key": DATA_GOV_IN_API_KEY,
                "format": "json",
                "limit": batch_limit,
                "offset": offset,
            }
            if state:
                params["filters[state]"] = state
            if commodity:
                params["filters[commodity]"] = commodity

            resp = requests.get(AGMARKNET_HISTORY_URL, params=params, headers=_HEADERS, timeout=30)
            resp.raise_for_status()
            batch = (resp.json() or {}).get("records", []) or []
            if not batch:
                break
            fetched+=len(batch)
            recent_batch = [
                r for r in batch
                if (_normalize_date(r.get("arrival_date") or r.get("Arrival_Date")) or "9999-12-31") >= cutoff_dt
            ]
            saved += upsert_mandi_records(recent_batch)

            if len(batch) < batch_limit:
                break
            offset += batch_limit

        return {"ok": True, "fetched":fetched,"saved": saved, "cutoff_date": cutoff_dt, "error": ""}
    except Exception as exc:
        return {"ok": False, "saved": saved, "error": str(exc)}

ALL_INDIAN_STATES = [
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
    "Delhi",
    "Jammu and Kashmir",
    "Puducherry",
]


def backfill_all_states(
    days: int = 180,
    per_state_max: int = 2500,
    pause_seconds: float = 0.4,
) -> Dict[str, Any]:
    """Iterates across all Indian states and backfills historical mandi data into SQLite."""
    init_mandi_history_db()
    if not DATA_GOV_IN_API_KEY:
        return {"ok": False, "total_saved": 0, "states_with_data": 0, "errors": ["DATA_GOV_IN_API_KEY missing"]}

    total_saved = 0
    states_with_data = 0
    errors: List[str] = []

    for st_name in ALL_INDIAN_STATES:
        res = backfill_agmarknet_history(
            days=days,
            max_records=per_state_max,
            state=st_name,
        )
        saved = int(res.get("saved", 0))
        total_saved += saved
        if saved > 0:
            states_with_data += 1
        if not res.get("ok") and res.get("error"):
            errors.append(f"{st_name}: {res['error']}")
        print(f"[Backfill] {st_name}: saved={saved}")
        time.sleep(pause_seconds)

    return {
        "ok": len(errors) == 0,
        "total_saved": total_saved,
        "states_with_data": states_with_data,
        "errors": errors[:10],
    }

def _seconds_until_next_run(target_hour: int = 20, target_minute: int = 30) -> float:
    now = datetime.now()
    run_at = now.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
    if run_at <= now:
        run_at += timedelta(days=1)
    return max(30.0, (run_at - now).total_seconds())


def _daily_worker(hour: int = 20, minute: int = 30) -> None:
    while True:
        sleep_s = _seconds_until_next_run(hour, minute)
        time.sleep(sleep_s)
        sync_mandi_snapshot(max_records=3000)


def ensure_mandi_scheduler_started(hour: int = 20, minute: int = 30) -> None:
    """Starts a daemon background thread once per process and syncs if DB is empty."""
    global _SCHEDULER_STARTED
    init_mandi_history_db()

    with get_mandi_conn() as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM mandi_prices").fetchone()[0]

    if row_count == 0 and DATA_GOV_IN_API_KEY:
        sync_mandi_snapshot(max_records=2000)

    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return
        t = threading.Thread(target=_daily_worker, args=(hour, minute), daemon=True, name="mandi-daily-sync")
        t.start()
        _SCHEDULER_STARTED = True

def get_mandi_stats() -> Dict[str, Any]:
    """Returns actual row and date/state coverage stored in SQLite."""
    init_mandi_history_db()
    with get_mandi_conn() as conn:
        total_rows = conn.execute("SELECT COUNT(*) FROM mandi_prices").fetchone()[0]
        distinct_dates = conn.execute("SELECT COUNT(DISTINCT arrival_date) FROM mandi_prices").fetchone()[0]
        distinct_states = conn.execute("SELECT COUNT(DISTINCT state) FROM mandi_prices").fetchone()[0]
        min_dt, max_dt = conn.execute(
            "SELECT MIN(arrival_date), MAX(arrival_date) FROM mandi_prices"
        ).fetchone()
    return {
        "total_rows": total_rows,
        "distinct_dates": distinct_dates,
        "distinct_states": distinct_states,
        "min_date": min_dt,
        "max_date": max_dt,
    }
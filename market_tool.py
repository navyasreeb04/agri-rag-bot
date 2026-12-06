from datetime import datetime
from typing import Any, Dict, List
import requests
from langchain.tools import tool

from config import DATA_GOV_IN_API_KEY
from weather_tool import fetch_weather_and_place

AGMARKNET_RESOURCE = "9ef84268-d588-465a-a308-a864a43d0070"
AGMARKNET_URL = f"https://api.data.gov.in/resource/{AGMARKNET_RESOURCE}"

_HEADERS = {"User-Agent": "AgriAssist/1.0 (contact: agrilessist@example.com)"}

COMMODITY_ALIASES = {
    "corn": "Maize",
    "sweet corn": "Maize",
    "makka": "Maize",
    "maize": "Maize",
    "rice": "Rice",
    "paddy": "Paddy(Dhan)(Common)",
    "dhan": "Paddy(Dhan)(Common)",
    "wheat": "Wheat",
    "cotton": "Cotton",
    "tomato": "Tomato",
    "onion": "Onion",
    "soyabean": "Soyabean",
    "soybean": "Soyabean",
    "groundnut": "Groundnut",
    "chilli": "Green Chilli",
    "green chilli": "Green Chilli",
}


def _normalize_commodity(commodity: str) -> str:
    c = (commodity or "").strip()
    if not c:
        return ""
    return COMMODITY_ALIASES.get(c.lower(), c)


def _parse_arrival_date(val: Any) -> datetime:
    s = str(val or "").strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:10], fmt)
        except ValueError:
            continue
    return datetime.min


def _query_agmarknet(commodity: str, state: str) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {
        "api-key": DATA_GOV_IN_API_KEY,
        "format": "json",
        "limit": 500,
    }
    if commodity:
        params["filters[commodity]"] = commodity
    if state:
        params["filters[state]"] = state

    resp = requests.get(AGMARKNET_URL, params=params, headers=_HEADERS, timeout=20)
    resp.raise_for_status()
    records = (resp.json() or {}).get("records", []) or []

    if not records and commodity and "(" in commodity:
        base_comm = commodity.split("(", 1)[0].strip()
        params["filters[commodity]"] = base_comm
        resp2 = requests.get(AGMARKNET_URL, params=params, headers=_HEADERS, timeout=20)
        resp2.raise_for_status()
        records = (resp2.json() or {}).get("records", []) or []

    def _matches(rec: Dict[str, Any]) -> bool:
        rc = (rec.get("commodity") or "").lower()
        rs = (rec.get("state") or "").lower()
        c_low = commodity.lower()
        s_low = state.lower()
        ok_c = (not c_low) or (c_low in rc) or (rc in c_low) or (c_low.split("(")[0].strip() in rc)
        ok_s = (not s_low) or (s_low in rs) or (rs in s_low)
        return ok_c and ok_s

    return [r for r in records if _matches(r)]


@tool
def get_market_prices(commodity: str, state: str = "", city: str = "") -> str:
    """Resolve current place & weather via weather_tool/geo_tool, then query data.gov.in for commodity mandi prices."""
    norm_commodity = _normalize_commodity(commodity)
    state_clean = (state or "").strip()
    city_clean = (city or "").strip()
    place_info = fetch_weather_and_place(city=city_clean, state=state_clean)
    resolved_state = state_clean or place_info.get("state", "")
    resolved_city = city_clean or ("" if state_clean else place_info.get("city", ""))

    try:
        records = _query_agmarknet(norm_commodity, resolved_state)
        if not records and resolved_state:
            records = _query_agmarknet(norm_commodity, "")
    except Exception as e:
        return (
            f"Market API error for '{norm_commodity or commodity}' "
            f"(place={resolved_city or 'N/A'}, state={resolved_state or 'N/A'}): {e}"
        )

    if not records:
        return (
            f"No Agmarknet price records found for '{norm_commodity or commodity}' "
            f"in {resolved_city or 'your area'}, {resolved_state or 'India'} in recent days. "
            f"({place_info.get('summary', '')})"
        )

    records.sort(key=lambda r: _parse_arrival_date(r.get("arrival_date")), reverse=True)
    latest_dt = _parse_arrival_date(records[0].get("arrival_date"))
    latest_str = latest_dt.strftime("%Y-%m-%d") if latest_dt != datetime.min else str(records[0].get("arrival_date", ""))

    same_day = [
        r for r in records
        if (_parse_arrival_date(r.get("arrival_date")).strftime("%Y-%m-%d") == latest_str)
    ]
    if resolved_city:
        c_low = resolved_city.lower()
        same_day = sorted(
            same_day,
            key=lambda r: (
                0 if (c_low in (r.get("market") or "").lower() or c_low in (r.get("district") or "").lower()) else 1
            ),
        )
    top_rows = same_day[:5]

    lines = [
        f"Context from Weather/Geo: {place_info.get('summary', '')}",
        f"Mandi prices for {norm_commodity or commodity} | State: {resolved_state or 'Multiple/All'} | Arrival Date: {latest_str}:",
    ]
    for rec in top_rows:
        lines.append(
            f"- Market: {rec.get('market', '?')} | District: {rec.get('district', '?')} | "
            f"State: {rec.get('state', '?')} | Modal: Rs. {rec.get('modal_price', '?')} / {rec.get('unit', 'Quintal')} | "
            f"Min: Rs. {rec.get('min_price', '?')} | Max: Rs. {rec.get('max_price', '?')} | Date: {rec.get('arrival_date', latest_str)}"
        )
    lines.append("Source: AGMARKNET via data.gov.in")
    return "\n".join(lines)
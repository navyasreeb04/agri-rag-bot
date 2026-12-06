import os
from typing import Any, Dict, Optional, Tuple
import requests
from langchain.tools import tool

from geo_tool import get_user_location


def _parse_geo_location() -> Tuple[Optional[str], Optional[str], str]:
    """Extract (city, state, raw_geo_msg) from get_user_location()."""
    loc_str = get_user_location.invoke({})
    if "located in " not in loc_str:
        return None, None, loc_str
    tail = loc_str.split("located in ", 1)[1].rstrip(".")
    parts = [p.strip() for p in tail.split(",") if p.strip()]
    city = parts[0] if len(parts) >= 1 and parts[0] != "Unknown City" else None
    state = parts[1] if len(parts) >= 2 and parts[1] != "Unknown Region" else None
    return city, state, loc_str


def fetch_weather_and_place(city: Optional[str] = None, state: Optional[str] = None) -> Dict[str, Any]:
    """Resolve place from explicit args or IP geo_tool, and fetch current OpenWeather conditions."""
    geo_city, geo_state, raw_geo = _parse_geo_location()
    city_clean = (city or "").strip()
    state_clean = (state or "").strip()
    resolved_city = city_clean or geo_city or ""
    resolved_state = state_clean or ("" if city_clean else (geo_state or ""))

    api_key = os.environ.get("OPENWEATHER_API_KEY")
    if not resolved_city:
        return {
            "ok": False,
            "city": "",
            "state": resolved_state,
            "geo_source": raw_geo,
            "summary": f"Could not determine city from request or IP ({raw_geo}).",
        }

    if not api_key:
        return {
            "ok": False,
            "city": resolved_city,
            "state": resolved_state,
            "geo_source": raw_geo,
            "summary": f"Place from IP/input: {resolved_city}, {resolved_state or 'state unknown'}. OPENWEATHER_API_KEY is not set.",
        }

    try:
        resp = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": resolved_city, "appid": api_key, "units": "metric"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()

        coord = data.get("coord") or {}
        if not resolved_state and coord.get("lat") is not None and coord.get("lon") is not None:
            geo_resp = requests.get(
                "https://api.openweathermap.org/geo/1.0/reverse",
                params={"lat": coord["lat"], "lon": coord["lon"], "limit": 1, "appid": api_key},
                timeout=15,
            )
            if geo_resp.ok and isinstance(geo_resp.json(), list) and geo_resp.json():
                resolved_state = (geo_resp.json()[0].get("state") or "").strip()

        api_city = (data.get("name") or resolved_city).strip()
        temp = data.get("main", {}).get("temp")
        humidity = data.get("main", {}).get("humidity")
        weather_list = data.get("weather") or [{}]
        desc = weather_list[0].get("description", "N/A")

        summary = (
            f"Place (via IP/input): {api_city}, {resolved_state or 'state unknown'} | "
            f"Current weather: {desc}, {temp}°C, humidity {humidity}%."
        )
        return {
            "ok": True,
            "city": api_city,
            "state": resolved_state,
            "geo_source": raw_geo,
            "temp_c": temp,
            "humidity": humidity,
            "description": desc,
            "summary": summary,
        }
    except Exception as e:
        return {
            "ok": False,
            "city": resolved_city,
            "state": resolved_state,
            "geo_source": raw_geo,
            "summary": f"Place (via IP/input): {resolved_city}, {resolved_state or 'state unknown'}. Weather lookup error: {e}",
        }


@tool
def get_current_weather(city: str = "", state: str = "") -> str:
    """Fetches current weather and resolves city/state via geo_tool for a given or IP-detected place."""
    return fetch_weather_and_place(city=city, state=state)["summary"]
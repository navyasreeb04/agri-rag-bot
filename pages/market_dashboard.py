import json
from pathlib import Path
from typing import Optional
import urllib.request
import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATA_DIR
from mandi_scheduler import (
    MANDI_DB_PATH,
    ensure_mandi_scheduler_started,
    get_mandi_conn,
    sync_mandi_snapshot,
)

st.set_page_config(
    page_title="AgriAssist | Mandi Price Explorer",
    page_icon="📊",
    layout="wide",
)

# Auth guard: require active session from app.py
if not st.session_state.get("auth_user"):
    st.warning("Please sign in on the main AgriAssist page first.")
    if st.button("← Go to Sign In"):
        st.switch_page("app.py")
    st.stop()

STATE_NAME_ALIASES = {
    "orissa": "Odisha",
    "odisha": "Odisha",
    "pondicherry": "Puducherry",
    "puducherry": "Puducherry",
    "nct of delhi": "Delhi",
    "delhi": "Delhi",
    "jammu and kashmir": "Jammu & Kashmir",
    "jammu & kashmir": "Jammu & Kashmir",
    "andaman and nicobar islands": "Andaman & Nicobar",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "telangana": "Telangana",
    "andhra pradesh": "Andhra Pradesh",
}

STATE_CENTROIDS = {
    "Andhra Pradesh": (15.9129, 79.7400),
    "Telangana": (18.1124, 79.0193),
    "Karnataka": (15.3173, 75.7139),
    "Tamil Nadu": (11.1271, 78.6569),
    "Maharashtra": (19.7515, 75.7139),
    "Gujarat": (22.2587, 71.1924),
    "Madhya Pradesh": (22.9734, 78.6569),
    "Rajasthan": (27.0238, 74.2179),
    "Uttar Pradesh": (26.8467, 80.9462),
    "Bihar": (25.0961, 85.3131),
    "West Bengal": (22.9868, 87.8550),
    "Odisha": (20.9517, 85.0985),
    "Punjab": (31.1471, 75.3412),
    "Haryana": (29.0588, 76.0856),
    "Kerala": (10.8505, 76.2711),
    "Assam": (26.2006, 92.9376),
    "Chhattisgarh": (21.2787, 81.8661),
    "Jharkhand": (23.6102, 85.2799),
    "Himachal Pradesh": (31.1048, 77.1734),
    "Uttarakhand": (30.0668, 79.0193),
    "Delhi": (28.7041, 77.1025),
}

GEOJSON_URLS = [
    "https://raw.githubusercontent.com/udit-001/india-maps-data/main/geojson/india.geojson",
    "https://raw.githubusercontent.com/Subhash9325/GeoJson-Data-of-Indian-States/master/Indian_States.json",
]

WINDOW_DAYS = {
    "7 Days": 7,
    "1 Month": 30,
    "3 Months": 90,
    "6 Months": 180,
    "All Stored": None,
}


def _normalize_state_name(name: str) -> str:
    s = (name or "").strip()
    return STATE_NAME_ALIASES.get(s.lower(), s)


def _is_valid_geojson(data: dict) -> bool:
    feats = data.get("features") if isinstance(data, dict) else None
    return bool(feats and isinstance(feats, list) and len(feats) >= 5)


@st.cache_data(ttl=86400)
def _load_india_geojson() -> Optional[dict]:
    local_path = Path(DATA_DIR) / "india_states.geojson"
    raw_text = ""

    for p in (local_path, Path("india_states.geojson")):
        if p.is_file():
            try:
                candidate = p.read_text(encoding="utf-8")
                parsed = json.loads(candidate)
                if _is_valid_geojson(parsed):
                    raw_text = candidate
                    break
            except Exception:
                raw_text = ""

    if not raw_text:
        for url in GEOJSON_URLS:
            try:
                with urllib.request.urlopen(url, timeout=12) as resp:
                    candidate = resp.read().decode("utf-8")
                parsed = json.loads(candidate)
                if _is_valid_geojson(parsed):
                    raw_text = candidate
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    local_path.write_text(raw_text, encoding="utf-8")
                    break
            except Exception:
                raw_text = ""

    if not raw_text:
        return None

    try:
        data = json.loads(raw_text)
        for feat in data.get("features", []):
            props = feat.setdefault("properties", {})
            raw_name = (
                props.get("ST_NM")
                or props.get("st_nm")
                or props.get("name")
                or props.get("NAME_1")
                or props.get("State_Name")
                or ""
            )
            props["_state_norm"] = _normalize_state_name(str(raw_name))
        return data
    except Exception:
        return None


@st.cache_data(ttl=300)
def _load_history_df(_db_mtime: float) -> pd.DataFrame:
    query = """
        SELECT arrival_date, state, district, market, commodity, variety, grade,
               min_price, max_price, modal_price, synced_at
        FROM mandi_prices
    """
    with get_mandi_conn() as conn:
        df = pd.read_sql_query(query, conn)
    if df.empty:
        return df
    df["arrival_date_dt"] = pd.to_datetime(df["arrival_date"], errors="coerce")
    df = df.dropna(subset=["arrival_date_dt"])
    df["state_norm"] = df["state"].apply(_normalize_state_name)
    for col in ("min_price", "max_price", "modal_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _get_db_mtime() -> float:
    return MANDI_DB_PATH.stat().st_mtime if MANDI_DB_PATH.is_file() else 0.0


def _render_india_map(map_df: pd.DataFrame, color_col: str, color_label: str, hover_cols: dict) -> None:
    geojson = _load_india_geojson()
    if geojson is not None:
        fig_map = px.choropleth(
            map_df,
            geojson=geojson,
            locations="state_norm",
            featureidkey="properties._state_norm",
            color=color_col,
            hover_name="state_norm",
            hover_data=hover_cols,
            color_continuous_scale="YlGn",
            labels={color_col: color_label},
        )
        fig_map.update_geos(
            projection_type="mercator",
            lonaxis_range=[68.0, 98.0],
            lataxis_range=[6.0, 37.5],
            showcountries=True,
            countrycolor="#cbd5e1",
            showland=True,
            landcolor="#f8fafc",
            visible=False,
        )
        fig_map.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=540)
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        geo_pts = map_df[map_df["state_norm"].isin(STATE_CENTROIDS)].copy()
        geo_pts["lat"] = geo_pts["state_norm"].map(lambda s: STATE_CENTROIDS[s][0])
        geo_pts["lon"] = geo_pts["state_norm"].map(lambda s: STATE_CENTROIDS[s][1])
        fig_geo = px.scatter_geo(
            geo_pts,
            lat="lat",
            lon="lon",
            color=color_col,
            size=color_col,
            hover_name="state_norm",
            hover_data=list(hover_cols.keys()),
            color_continuous_scale="YlGn",
            size_max=28,
        )
        fig_geo.update_geos(
            projection_type="mercator",
            lonaxis_range=[68.0, 98.0],
            lataxis_range=[6.0, 37.5],
            showcountries=True,
            showland=True,
            landcolor="#eef5f0",
        )
        fig_geo.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=540)
        st.plotly_chart(fig_geo, use_container_width=True)


ensure_mandi_scheduler_started(hour=20, minute=30)

top_left, top_right = st.columns([6, 2])
with top_left:
    st.title("📊 Mandi Price Explorer")
    st.caption(
        f"Signed in as **`{st.session_state.auth_user}`** · Persisted in `data/mandi_history.sqlite` · "
        "Source: AGMARKNET via data.gov.in"
    )
with top_right:
    if st.button("← Back to Chat", use_container_width=True):
        st.switch_page("app.py")

if st.button("🔄 Sync Latest Prices from API Now"):
    with st.spinner("Fetching latest mandi prices..."):
        res = sync_mandi_snapshot(max_records=3000)
    _load_history_df.clear()
    if res["ok"]:
        st.success(f"Synced {res['saved']} records into persistent SQLite storage.")
    else:
        st.warning(f"API sync issue (existing stored data kept): {res['error']}")
    st.rerun()

df_all = _load_history_df(_get_db_mtime())

if df_all.empty:
    st.info(
        "No mandi price records are in `data/mandi_history.sqlite` yet. "
        "Click **Sync Latest Prices from API Now** above or run `backfill_mandi.py`."
    )
    st.stop()

f1, f2, f3, f4 = st.columns([1.2, 1.5, 1.5, 1.4])
with f1:
    window_label = st.selectbox("Time Window", list(WINDOW_DAYS.keys()), index=1)

max_dt = df_all["arrival_date_dt"].max()
days_back = WINDOW_DAYS[window_label]
if days_back is not None:
    cutoff_dt = max_dt - pd.Timedelta(days=days_back)
    df_win = df_all[df_all["arrival_date_dt"] >= cutoff_dt].copy()
else:
    df_win = df_all.copy()

if df_win.empty:
    df_win = df_all.copy()

state_options = ["All India"] + sorted(df_win["state_norm"].dropna().unique().tolist())
with f2:
    selected_state = st.selectbox("State", state_options, index=0)

df_state = df_win if selected_state == "All India" else df_win[df_win["state_norm"] == selected_state].copy()
comm_options = ["Select a Commodity..."] + sorted(df_state["commodity"].dropna().unique().tolist())
with f3:
    selected_commodity = st.selectbox("Commodity", comm_options, index=0)

district_options = ["All Districts"] + sorted(
    d for d in df_state["district"].dropna().unique().tolist() if str(d).strip()
)
default_dist = (st.session_state.get("loc_district") or "").strip()
dist_idx = district_options.index(default_dist) if default_dist in district_options else 0
with f4:
    selected_district = st.selectbox("District (Optional)", district_options, index=dist_idx)

# ============================================================
# ALL-INDIA MAP: COMMODITY-SPECIFIC WHEN PICKED, ELSE PEAK ITEM PER STATE
# ============================================================
if selected_state == "All India" and selected_district == "All Districts":
    valid_modal = df_win.dropna(subset=["modal_price"]).copy()
    if valid_modal.empty:
        st.warning("No modal price records available in the selected window.")
    elif selected_commodity != "Select a Commodity...":
        st.subheader(f"🗺️ India Map — {selected_commodity} Modal Price by State")
        comm_map_df = (
            valid_modal[valid_modal["commodity"].str.lower() == selected_commodity.lower()]
            .groupby("state_norm", as_index=False)
            .agg(
                avg_modal_price=("modal_price", "mean"),
                max_modal_price=("modal_price", "max"),
                markets_count=("market", "nunique"),
                latest_date=("arrival_date", "max"),
            )
        )
        if comm_map_df.empty:
            st.warning(f"No records found for **{selected_commodity}** across states in {window_label}.")
        else:
            _render_india_map(
                comm_map_df,
                color_col="avg_modal_price",
                color_label=f"{selected_commodity} Avg Modal (₹/Q)",
                hover_cols={
                    "avg_modal_price": ":,.0f",
                    "max_modal_price": ":,.0f",
                    "markets_count": True,
                    "latest_date": True,
                },
            )
    else:
        st.subheader("🗺️ India Map — Peak-Priced Commodity per State (Hover)")
        st.caption(
            "Select a **Commodity** above to compare apples-to-apples prices across states; "
            "with no commodity chosen, hovering shows each state's highest-priced reported item."
        )
        idx_max = valid_modal.groupby("state_norm")["modal_price"].idxmax()
        peak_df = valid_modal.loc[
            idx_max, ["state_norm", "commodity", "market", "district", "modal_price", "arrival_date"]
        ].rename(
            columns={
                "commodity": "peak_commodity",
                "modal_price": "peak_modal_price",
                "market": "peak_market",
            }
        )
        _render_india_map(
            peak_df,
            color_col="peak_modal_price",
            color_label="Peak Modal Price (₹/Q)",
            hover_cols={
                "peak_commodity": True,
                "peak_modal_price": ":,.0f",
                "peak_market": True,
                "arrival_date": True,
            },
        )

# ============================================================
# FILTERED VIEW: LINE GRAPH (WHEN 2+ DATES) OR MARKET COMPARISON
# ============================================================
df_filtered = df_state.copy()
if selected_commodity != "Select a Commodity...":
    df_filtered = df_filtered[df_filtered["commodity"].str.lower() == selected_commodity.lower()]
if selected_district != "All Districts":
    df_filtered = df_filtered[df_filtered["district"].str.lower() == selected_district.lower()]

if selected_commodity != "Select a Commodity..." or selected_district != "All Districts" or selected_state != "All India":
    if df_filtered.empty:
        st.warning(
            f"No records found for **{selected_commodity if selected_commodity != 'Select a Commodity...' else 'any commodity'}** in "
            f"**{selected_district + ', ' if selected_district != 'All Districts' else ''}{selected_state}** "
            f"({window_label})."
        )
        if selected_commodity != "Select a Commodity...":
            alt_df = df_win[df_win["commodity"].str.lower() == selected_commodity.lower()].copy()
            if not alt_df.empty:
                st.subheader(f"Where **{selected_commodity}** Is Reported ({window_label})")
                alt_agg = (
                    alt_df.groupby(["state_norm", "district"], as_index=False)["modal_price"]
                    .mean()
                    .sort_values("modal_price", ascending=False)
                    .head(15)
                )
                alt_agg["region"] = alt_agg["district"] + " (" + alt_agg["state_norm"] + ")"
                fig_alt = px.bar(
                    alt_agg,
                    x="region",
                    y="modal_price",
                    labels={"region": "District (State)", "modal_price": "Avg Modal Price (₹/Quintal)"},
                )
                fig_alt.update_layout(xaxis_tickangle=-30, height=360)
                st.plotly_chart(fig_alt, use_container_width=True)
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Avg Modal Price", f"₹ {df_filtered['modal_price'].mean():,.0f}/Q")
        k2.metric("Min Price", f"₹ {df_filtered['min_price'].min():,.0f}/Q" if df_filtered["min_price"].notna().any() else "N/A")
        k3.metric("Max Price", f"₹ {df_filtered['max_price'].max():,.0f}/Q" if df_filtered["max_price"].notna().any() else "N/A")
        k4.metric("Markets / Mandis", int(df_filtered["market"].nunique()))

        unique_dates = df_filtered["arrival_date_dt"].dt.normalize().nunique()
        if unique_dates >= 2:
            trend_df = (
                df_filtered.groupby(["arrival_date_dt", "market"], as_index=False)["modal_price"]
                .mean()
                .sort_values("arrival_date_dt")
            )
            top_markets = (
                trend_df.groupby("market")["modal_price"]
                .mean()
                .sort_values(ascending=False)
                .head(6)
                .index.tolist()
            )
            trend_df = trend_df[trend_df["market"].isin(top_markets)]
            fig_line = px.line(
                trend_df,
                x="arrival_date_dt",
                y="modal_price",
                color="market",
                markers=True,
                labels={"arrival_date_dt": "Arrival Date", "modal_price": "Modal Price (₹/Quintal)", "market": "Market"},
                title=f"Modal Price Trend ({window_label})",
            )
            fig_line.update_layout(height=400)
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            snap_df = (
                df_filtered.groupby(["market", "district"], as_index=False)
                .agg(min_price=("min_price", "min"), modal_price=("modal_price", "mean"), max_price=("max_price", "max"))
                .sort_values("modal_price", ascending=False)
                .head(20)
            )
            snap_df["market_label"] = snap_df["market"] + " (" + snap_df["district"] + ")"
            fig_bar = px.bar(
                snap_df,
                x="market_label",
                y=["min_price", "modal_price", "max_price"],
                barmode="group",
                labels={"market_label": "Market (District)", "value": "Price (₹/Quintal)", "variable": "Price Type"},
                title="Market Price Comparison (Min / Modal / Max)",
            )
            fig_bar.update_layout(xaxis_tickangle=-30, height=400)
            st.plotly_chart(fig_bar, use_container_width=True)

        with st.expander("📋 View Mandi Records Table"):
            display_cols = [
                "arrival_date",
                "state",
                "district",
                "market",
                "commodity",
                "variety",
                "min_price",
                "modal_price",
                "max_price",
            ]
            st.dataframe(df_filtered[display_cols].sort_values("arrival_date", ascending=False), use_container_width=True)
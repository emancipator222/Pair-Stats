import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Set

import altair as alt
import pandas as pd
import requests
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

from core.favorites_store import DEFAULT_FAV_PATH, dedup_favorites, load_favorites, save_favorites
from core.hyperliquid_catalog import canonicalize_symbol, get_canonical_map
from core.metrics import compute_pair_metrics, INTERVAL_MS
from core.signals_scan import compute_signal_for_pair, fetch_prices_for_assets
from core.time_utils import ensure_utc_col

# --- Configuration & Constants ---
HL_INFO_URL = "https://api.hyperliquid.xyz/info"
DEFAULT_N_CANDLES_BT = 5000
DEFAULT_USE_LOG = True
DEFAULT_ROLLING_DDOF = 1

# Gray Palette Definition (Light Theme)
PALETTE = {
    "bg": "#ffffff",        # White
    "panel": "#f4f4f5",     # Zinc 100
    "border": "#e4e4e7",    # Zinc 200
    "text": "#09090b",      # Zinc 950
    "muted": "#71717a",     # Zinc 500
    "accent": "#18181b",    # Zinc 900
    "accent_alt": "#52525b",# Zinc 600
    "chart_line": "#18181b",
    "chart_up": "#18181b",
    "chart_down": "#a1a1aa",
}

def inject_custom_style() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;500&display=swap');
        
        :root {{
            --bg: {PALETTE["bg"]};
            --panel: {PALETTE["panel"]};
            --border: {PALETTE["border"]};
            --text: {PALETTE["text"]};
            --muted: {PALETTE["muted"]};
            --accent: {PALETTE["accent"]};
        }}

        .stApp {{
            background-color: var(--bg);
            font-family: 'Inter', sans-serif;
            color: var(--text);
        }}

        h1, h2, h3, h4, h5, h6 {{
            font-family: 'Inter', sans-serif;
            font-weight: 600;
            color: var(--text);
            letter-spacing: -0.02em;
        }}

        /* Metrics */
        [data-testid="stMetric"] {{
            background-color: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 12px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }}
        [data-testid="stMetricLabel"] {{ color: var(--muted); font-size: 0.8rem; }}
        [data-testid="stMetricValue"] {{ color: var(--text); font-family: 'Roboto Mono', monospace; }}

        /* Buttons */
        [data-testid="stButton"] > button {{
            background-color: var(--panel);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 6px;
            transition: all 0.2s;
        }}
        [data-testid="stButton"] > button:hover {{
            border-color: var(--accent);
            color: var(--bg);
            background-color: var(--accent);
        }}

        /* Inputs */
        .stTextInput > div > div > input, .stSelectbox > div > div > div, .stTextArea > div > div > textarea {{
            background-color: var(--panel);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 6px;
        }}
        
        /* Tables */
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 8px;
        }}

        /* Expander */
        .streamlit-expanderHeader {{
            background-color: var(--panel);
            color: var(--text);
            border-radius: 6px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# --- Helpers ---

@st.cache_resource
def get_requests_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=20)
    session.mount("https://", adapter)
    return session

@st.cache_data(ttl=3600)
def cached_canonical_map() -> Dict[str, str]:
    return get_canonical_map()

def fetch_candles_with_retry(coin: str, interval: str, n_candles: int) -> pd.Series:
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported interval: {interval}")
    
    now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    interval_ms = INTERVAL_MS[interval]
    start_ms = now_ms - n_candles * interval_ms
    
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": coin,
            "interval": interval,
            "startTime": start_ms,
            "endTime": now_ms,
        },
    }
    
    session = get_requests_session()
    backoff = 0.5
    
    for attempt in range(4):
        try:
            resp = session.post(HL_INFO_URL, json=payload, timeout=10)
            if resp.status_code == 429:
                time.sleep(backoff * (2 ** attempt))
                continue
            resp.raise_for_status()
            data = resp.json()
            df = pd.DataFrame(data)
            if df.empty:
                return pd.Series(dtype=float)
            df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
            df.set_index("time", inplace=True)
            df.sort_index(inplace=True)
            return df["c"].astype(float)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(backoff * (2 ** attempt))
    return pd.Series(dtype=float)

@st.cache_data(ttl=60)
def cached_price_series(coin: str, interval: str = "1h", n_candles: int = DEFAULT_N_CANDLES_BT) -> pd.Series:
    return fetch_candles_with_retry(coin, interval=interval, n_candles=n_candles)

def normalize_pair_str(pair_str: str) -> Optional[Tuple[str, str]]:
    cleaned = pair_str.replace("/", " ").replace(",", " ").strip()
    parts = [p.strip() for p in cleaned.split() if p.strip()]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]

def canonicalize_pair_tokens(token_a: str, token_b: str, canonical_map: Dict[str, str]) -> Tuple[Optional[str], Optional[str]]:
    a = canonicalize_symbol(token_a, canonical_map)
    b = canonicalize_symbol(token_b, canonical_map)
    return a, b

def load_favorites_state(canonical_map: Dict[str, str]) -> List[Dict]:
    if "favorites_pairs" not in st.session_state:
        st.session_state["favorites_pairs"] = load_favorites(DEFAULT_FAV_PATH)
    return st.session_state["favorites_pairs"]

def save_favorites_state(favs: List[Dict], canonical_map: Dict[str, str]) -> None:
    st.session_state["favorites_pairs"] = favs
    save_favorites(favs, DEFAULT_FAV_PATH)

# --- Core Logic ---

def scan_signals(
    favorites: List[Dict],
    interval: str,
    window: int,
    entry_z: float,
    canonical_map: Dict[str, str],
) -> pd.DataFrame:
    enabled_pairs = [f for f in favorites if f.get("enabled", True)]
    normalized_pairs = []
    
    for fav in enabled_pairs:
        a = canonicalize_symbol(fav.get("a", ""), canonical_map)
        b = canonicalize_symbol(fav.get("b", ""), canonical_map)
        if a and b:
            normalized_pairs.append({"a": a, "b": b})

    symbols = sorted({p["a"] for p in normalized_pairs} | {p["b"] for p in normalized_pairs})
    if not symbols:
        return pd.DataFrame()

    series_map = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_symbol = {
            executor.submit(fetch_candles_with_retry, sym, interval, DEFAULT_N_CANDLES_BT): sym
            for sym in symbols
        }
        for future in as_completed(future_to_symbol):
            sym = future_to_symbol[future]
            try:
                s = future.result()
                if not s.empty:
                    series_map[sym] = s
            except Exception:
                pass

    rows = []
    for pair in normalized_pairs:
        a, b = pair["a"], pair["b"]
        res = compute_signal_for_pair(
            a, b,
            series_map=series_map,
            window=window,
            entry_z=entry_z,
            interval=interval,
            use_log=DEFAULT_USE_LOG,
            ddof=DEFAULT_ROLLING_DDOF
        )
        if res.get("status") == "ok":
            rows.append({
                "pair": f"{a}/{b}",
                "A": a,
                "B": b,
                "z": res["z"],
                "abs_z": res["abs_z"],
                "signal": res["signal"],
                "half_life_h": res["half_life_h"],
                "corr": res["corr"],
                "updated_at": res["updated_at"]
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["updated_at"] = ensure_utc_col(df["updated_at"])
        df = df.sort_values("abs_z", ascending=False)
    return df

# --- Main App ---

def main():
    st.set_page_config(page_title="Signals Monitor", layout="wide", page_icon="📡")
    inject_custom_style()

    # --- Sidebar Parameters ---
    with st.sidebar:
        st.title("📡 Signals")
        st.markdown("---")
        
        st.subheader("Parameters")
        interval = st.selectbox("Interval", ["1h", "4h", "15m"], index=0)
        
        with st.expander("Strategy Settings", expanded=True):
            window = st.slider("Window (Z-Score)", 50, 500, 200, 25)
            entry_z = st.slider("Entry Z", 1.0, 3.0, 2.0, 0.1)
            exit_z = st.slider("Exit Z", 0.0, 1.5, 0.5, 0.1)
            corr_min = st.slider("Min Correlation", 0.0, 1.0, 0.85, 0.05)

        st.markdown("---")
        st.caption("Data provided by Hyperliquid")

    # --- Initialization ---
    try:
        canonical_map = cached_canonical_map()
    except Exception:
        st.error("Failed to load market data.")
        return

    if "last_scan_ts" not in st.session_state:
        st.session_state["last_scan_ts"] = None
    if "active_signals" not in st.session_state:
        st.session_state["active_signals"] = set()

    # --- Top Bar ---
    col_title, col_actions = st.columns([0.7, 0.3])
    with col_title:
        st.markdown("### Monitor & Favorites")
    with col_actions:
        col_ref, col_auto = st.columns(2)
        with col_ref:
            refresh = st.button("Refresh", use_container_width=True)
        with col_auto:
            auto_refresh = st.checkbox("Auto-Refresh", value=False)
            if auto_refresh and st_autorefresh:
                st_autorefresh(interval=60000, key="signal_autorefresh")

    # --- Favorites Management (Expander) ---
    with st.expander("⭐ Manage Favorites", expanded=False):
        col_add, col_list = st.columns([1, 2])
        
        with col_add:
            st.markdown("**Add Pairs**")
            new_pairs_text = st.text_area(
                "Enter pairs (e.g., BTC/ETH)", height=100,
                placeholder="BTC/ETH\nSOL/AVAX"
            )
            if st.button("Add to Favorites", use_container_width=True):
                lines = [l.strip() for l in new_pairs_text.splitlines() if l.strip()]
                favs = load_favorites_state(canonical_map)
                added_count = 0
                for line in lines:
                    norm = normalize_pair_str(line)
                    if norm:
                        a, b = canonicalize_pair_tokens(norm[0], norm[1], canonical_map)
                        if a and b:
                            # Check duplicate
                            if not any(f["a"] == a and f["b"] == b for f in favs):
                                favs.append({"a": a, "b": b, "enabled": True})
                                added_count += 1
                save_favorites_state(favs, canonical_map)
                if added_count > 0:
                    st.toast(f"Added {added_count} pairs.", icon="✅")
                else:
                    st.toast("No valid new pairs found.", icon="⚠️")

        with col_list:
            st.markdown("**Current Favorites**")
            favs = load_favorites_state(canonical_map)
            if favs:
                df_fav = pd.DataFrame(favs)
                edited_favs = st.data_editor(
                    df_fav,
                    column_config={
                        "a": "Asset A",
                        "b": "Asset B",
                        "enabled": st.column_config.CheckboxColumn("Active", width="small"),
                        "tag": st.column_config.TextColumn("Tag"),
                        "notes": st.column_config.TextColumn("Notes")
                    },
                    use_container_width=True,
                    num_rows="dynamic",
                    key="fav_editor_signals"
                )
                # Save on change logic could be here, but Streamlit data_editor usually needs a button or session state callback
                # We'll add a manual save for safety
                if st.button("Save Changes", key="save_favs_btn"):
                    save_favorites_state(edited_favs.to_dict(orient="records"), canonical_map)
                    st.toast("Favorites saved.", icon="💾")
            else:
                st.info("No favorites yet.")

    # --- Signal Scanning ---
    favs = load_favorites_state(canonical_map)
    if not favs:
        st.warning("Add favorites to start scanning.")
        return

    # --- Bulk Scan Section ---
    if "scan_results" not in st.session_state:
        st.session_state["scan_results"] = pd.DataFrame()

    st.markdown("### 📡 Bulk Scanner")
    if st.button("Scan All Favorites", use_container_width=True):
        with st.spinner("Scanning all favorites..."):
            df_res = scan_signals(favs, interval, window, entry_z, canonical_map)
            st.session_state["scan_results"] = df_res
    
    df_signals = st.session_state["scan_results"]

    if df_signals.empty:
        st.info("Click 'Scan All Favorites' to check for signals.")
        entry_signals = pd.DataFrame()
    else:
        # Filter for Entry Signals
        entry_signals = df_signals[df_signals["abs_z"] >= entry_z].copy()

    # --- Notification Logic ---
    
    
    current_signal_pairs = set(entry_signals["pair"].tolist()) if not entry_signals.empty else set()
    previous_signal_pairs = st.session_state["active_signals"]
    
    # Detect new signals
    new_signals = current_signal_pairs - previous_signal_pairs
    
    if new_signals:
        for pair in new_signals:
            # Get direction
            row = entry_signals[entry_signals["pair"] == pair].iloc[0]
            direction = "SHORT Ratio" if row["z"] > 0 else "LONG Ratio"
            st.toast(f"🚨 Signal: {pair} | {direction} | Z: {row['z']:.2f}", icon="🔥")
    
    # Update state
    st.session_state["active_signals"] = current_signal_pairs
    st.session_state["last_scan_ts"] = datetime.now(timezone.utc)

    # --- Display Signals ---
    st.markdown("### 📊 Active Signals")
    
    if not entry_signals.empty:
        # Styling the dataframe
        st.dataframe(
            entry_signals.style.format({
                "z": "{:.2f}",
                "abs_z": "{:.2f}",
                "half_life_h": "{:.1f}",
                "corr": "{:.2f}"
            }),
            use_container_width=True,
            column_config={
                "pair": "Pair",
                "signal": "Direction",
                "z": "Z-Score",
                "half_life_h": "Half-Life (h)",
                "corr": "Correlation",
                "updated_at": "Last Update"
            },
            hide_index=True
        )
    else:
        st.info(f"No signals matching |Z| >= {entry_z} at the moment.")

    # --- Detailed View & Chart ---
    st.markdown("---")
    st.markdown("### 🔎 Inspect Pair")
    
    # Combine all signals for selection, not just entries
    # Use all enabled favorites for selection
    fav_pairs_map = {}
    for f in favs:
        if f.get("enabled", True):
            a = canonicalize_symbol(f.get("a", ""), canonical_map)
            b = canonicalize_symbol(f.get("b", ""), canonical_map)
            if a and b:
                fav_pairs_map[f"{a}/{b}"] = {"a": a, "b": b}
    
    all_pairs = sorted(list(fav_pairs_map.keys()))
    
    c1, c2 = st.columns([1, 3])
    with c1:
        selected_pair = st.selectbox("Select Pair", all_pairs)
        
        # Independent analysis for the selected pair
        metrics = None
        
        if selected_pair:
            f_item = fav_pairs_map[selected_pair]
            asset_a = f_item["a"]
            asset_b = f_item["b"]
            
            # Fetch data just for this pair using the robust retry logic
            try:
                sa = cached_price_series(asset_a, interval=interval)
                sb = cached_price_series(asset_b, interval=interval)
                
                if not sa.empty and not sb.empty:
                    metrics, _, _ = compute_pair_metrics(
                        sa, sb, window=window, entry_z=entry_z, interval=interval
                    )
            except Exception:
                pass

        if metrics:
            st.metric("Z-Score", f"{metrics['current_zscore']:.2f}")
            st.metric("Correlation", f"{metrics['correlation']:.2f}")
            st.metric("Half-Life", f"{metrics['half_life_hours']:.1f} h")
            
            z_val = metrics['current_zscore']
            if abs(z_val) >= entry_z:
                st.success("ENTRY SIGNAL ACTIVE")
            elif abs(z_val) <= exit_z:
                st.caption("In Exit Zone")
            else:
                st.warning("No Man's Land")
        elif selected_pair:
            st.error("Could not load data for this pair.")
            
        st.markdown("---")
        chart_height = st.slider("Chart Height", min_value=200, max_value=1000, value=400, step=50)
        lookback = st.slider("Zoom (Last N Candles)", min_value=30, max_value=DEFAULT_N_CANDLES_BT, value=150, step=10)

    with c2:
        if selected_pair:
            with st.spinner("Loading chart..."):
                try:
                    # Data already fetched above via cached_price_series
                    f_item = fav_pairs_map[selected_pair]
                    asset_a = f_item["a"]
                    asset_b = f_item["b"]

                    sa = cached_price_series(asset_a, interval=interval)
                    sb = cached_price_series(asset_b, interval=interval)
                    
                    # Recompute Z series for plotting
                    metrics, ratio, z_series = compute_pair_metrics(
                        sa, sb, window=window, entry_z=entry_z, interval=interval
                    )
                    
                    z_df = z_series.to_frame(name="z").dropna().reset_index()
                    z_df = z_df.tail(lookback)
                    
                    # Altair Chart - Gray Theme
                    base = alt.Chart(z_df).encode(x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M")))
                    
                    line = base.mark_line(color=PALETTE["chart_line"], strokeWidth=1.5).encode(
                        y=alt.Y("z:Q", title="Z-Score"),
                        tooltip=["time:T", alt.Tooltip("z:Q", format=".2f")]
                    )
                    
                    # Thresholds
                    rules_data = pd.DataFrame([
                        {"z": entry_z, "label": "Entry (+)"},
                        {"z": -entry_z, "label": "Entry (-)"},
                        {"z": exit_z, "label": "Exit (+)"},
                        {"z": -exit_z, "label": "Exit (-)"},
                        {"z": 0, "label": "Mean"}
                    ])
                    
                    rules = alt.Chart(rules_data).mark_rule(
                        color=PALETTE["border"], 
                        strokeDash=[4, 4]
                    ).encode(y="z:Q")

                    # Highlight zones
                    area_up = base.mark_area(color=PALETTE["chart_up"], opacity=0.1).encode(
                        y=alt.Y("z:Q"), y2=alt.value(0)
                    ).transform_filter(alt.datum.z > 0)
                    
                    area_down = base.mark_area(color=PALETTE["chart_down"], opacity=0.1).encode(
                        y=alt.Y("z:Q"), y2=alt.value(0)
                    ).transform_filter(alt.datum.z < 0)

                    chart = alt.layer(line, rules, area_up, area_down).properties(
                        height=chart_height,
                        title=f"Z-Score: {selected_pair}"
                    ).interactive()
                    
                    chart = chart.configure_view(
                        stroke=PALETTE["border"]
                    ).configure_axis(
                        gridColor=PALETTE["border"],
                        domainColor=PALETTE["border"],
                        labelColor=PALETTE["muted"],
                        titleColor=PALETTE["muted"]
                    ).configure_title(
                        color=PALETTE["text"]
                    )

                    st.altair_chart(chart, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Could not render chart: {e}")

if __name__ == "__main__":
    main()
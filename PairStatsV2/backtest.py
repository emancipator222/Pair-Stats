import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Set
from uuid import uuid4

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

from core.favorites_store import DEFAULT_FAV_PATH, dedup_favorites, load_favorites, save_favorites
from core.hyperliquid_catalog import canonicalize_symbol, get_canonical_map, get_ranked_universe_df
from core.metrics import INTERVAL_MS, compute_pair_metrics, compute_z_series
from core.positions_store import (
    DEFAULT_ACTIVE_PATH,
    DEFAULT_CLOSED_PATH,
    close_position,
    load_positions,
    save_positions,
)
from core.signals_scan import compute_signal_for_pair, fetch_prices_for_assets, fetch_candles as fetch_candles_raw
from core.time_utils import ensure_utc, ensure_utc_col, ensure_utc_index

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_TIMEOUT = 10

DEFAULT_N_CANDLES_CORR = 800
DEFAULT_N_CANDLES_BT = 5000
DEFAULT_USE_LOG = True
DEFAULT_ROLLING_DDOF = 1

# --- Theme Configuration (Light Mode from signals.py) ---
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

@st.cache_resource(show_spinner=False)
def get_requests_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

def fetch_ranked_universe() -> pd.DataFrame:
    return get_ranked_universe_df()

def fetch_candles(coin: str, interval: str = "1h", n_candles: int = DEFAULT_N_CANDLES_BT) -> pd.DataFrame:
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

    # Retry logic with backoff
    max_retries = 5
    backoff_factor = 0.5
    data = []

    for attempt in range(max_retries):
        try:
            resp = session.post(HL_INFO_URL, json=payload, timeout=HL_TIMEOUT)
            if resp.status_code == 429:
                if attempt < max_retries - 1:
                    sleep_time = backoff_factor * (2 ** attempt) + random.uniform(0, 0.5)
                    time.sleep(sleep_time)
                    continue
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                raise e
            time.sleep(backoff_factor * (2 ** attempt))

    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError(f"No candles returned for {coin}")
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    df = df.set_index("time").sort_index()
    return df[["close"]]

def backtest_zscore_strategy(
    ratio: pd.Series,
    zscore: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    capital: float = 10_000.0,
    risk_per_trade: float = 0.2,
    interval: str = "1h",
) -> Tuple[Dict[str, float], pd.DataFrame, pd.Series]:
    df = pd.concat({"ratio": ratio, "z": zscore}, axis=1).dropna()
    if df.empty:
        return {}, pd.DataFrame(), pd.Series(dtype=float)

    bar_hours = INTERVAL_MS[interval] / 3600000.0
    position = 0
    entry_ratio = None
    entry_zscore = None
    entry_time = None
    entry_index = None
    notional = 0.0
    equity = capital
    equity_curve = []
    trade_returns = []
    trades = []

    prev_ratio = None
    for i, (ts, row) in enumerate(df.iterrows()):
        r = row["ratio"]
        z = row["z"]

        if prev_ratio is None:
            prev_ratio = r
            equity_curve.append(equity)
            continue

        if position != 0 and notional > 0:
            ret = position * (r / prev_ratio - 1.0)
            pnl = notional * ret
            equity += pnl

        equity_curve.append(equity)

        if position == 0:
            if z > entry_z:
                position = -1
                entry_ratio = r
                entry_zscore = z
                entry_time = ts
                entry_index = i
                notional = equity * risk_per_trade
            elif z < -entry_z:
                position = 1
                entry_ratio = r
                entry_zscore = z
                entry_time = ts
                entry_index = i
                notional = equity * risk_per_trade
        else:
            if abs(z) < exit_z:
                trade_ret = position * (r / entry_ratio - 1.0)
                trade_returns.append(trade_ret)
                holding_bars = i - entry_index if entry_index is not None else np.nan
                holding_hours = holding_bars * bar_hours if entry_index is not None else np.nan

                trades.append(
                    {
                        "entry_time": entry_time,
                        "exit_time": ts,
                        "side": "short_ratio" if position == -1 else "long_ratio",
                        "entry_z": entry_zscore,
                        "exit_z": z,
                        "entry_ratio": entry_ratio,
                        "exit_ratio": r,
                        "holding_period_bars": holding_bars,
                        "holding_period_hours": holding_hours,
                        "trade_return": trade_ret,
                        "trade_return_pct": trade_ret * 100.0,
                    }
                )

                position = 0
                entry_ratio = None
                entry_zscore = None
                entry_time = None
                entry_index = None
                notional = 0.0

        prev_ratio = r

    equity_series = pd.Series(equity_curve, index=df.index)
    total_return = float(equity_series.iloc[-1] / capital - 1.0)
    max_dd = float(((equity_series.cummax() - equity_series) / equity_series.cummax()).max())

    if trade_returns:
        win_rate = float(sum(1 for rr in trade_returns if rr > 0) / len(trade_returns))
        avg_trade = float(np.mean(trade_returns))
        avg_holding_hours = float(np.nanmean([t["holding_period_hours"] for t in trades]))
    else:
        win_rate = float("nan")
        avg_trade = float("nan")
        avg_holding_hours = float("nan")

    ret_series = equity_series.pct_change().dropna()
    if not ret_series.empty and ret_series.std() != 0:
        sharpe = float(np.sqrt(24 * 365) * ret_series.mean() / ret_series.std())
    else:
        sharpe = float("nan")

    summary = {
        "total_return": total_return,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "avg_trade_return": avg_trade,
        "sharpe": sharpe,
        "n_trades": len(trade_returns),
        "avg_holding_hours": avg_holding_hours,
    }

    trades_df = pd.DataFrame(trades)
    return summary, trades_df, equity_series

def parse_rank_ranges(range_str: str, max_rank: int) -> List[int]:
    """
    Parses a string like "1-10, 30-50" into a list of 1-based ranks.
    """
    selected_ranks = set()
    parts = range_str.split(',')
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            try:
                start_s, end_s = part.split('-')
                start = int(start_s)
                end = int(end_s)
                # Ensure start <= end
                if start > end:
                    start, end = end, start
                for r in range(start, end + 1):
                    if 1 <= r <= max_rank:
                        selected_ranks.add(r)
            except ValueError:
                continue
        else:
            try:
                r = int(part)
                if 1 <= r <= max_rank:
                    selected_ranks.add(r)
            except ValueError:
                continue
    return sorted(list(selected_ranks))

# ================== STREAMLIT DASHBOARD ==================

st.set_page_config(
    page_title="Backtest Pro (Light)",
    layout="wide",
    page_icon="📈"
)
inject_custom_style()

@st.cache_data(ttl=600)
def cached_ranked_universe() -> pd.DataFrame:
    return fetch_ranked_universe()

@st.cache_data(ttl=3600)
def cached_canonical_map() -> Dict[str, str]:
    return get_canonical_map()

@st.cache_data(ttl=900)
def cached_price_series(coin: str, interval: str = "1h", n_candles: int = DEFAULT_N_CANDLES_BT) -> pd.Series:
    df = fetch_candles(coin, interval=interval, n_candles=n_candles)
    return df["close"]

@st.cache_data(ttl=60)
def cached_price_series_fast(coin: str, interval: str = "1h", n_candles: int = DEFAULT_N_CANDLES_BT) -> pd.Series:
    return fetch_candles_raw(coin, interval=interval, n_candles=n_candles)

@st.cache_data(ttl=600)
def cached_corr_with_universe(
    asset_a: str, top_coins: List[str], interval: str, n_candles: int = DEFAULT_N_CANDLES_CORR
) -> pd.DataFrame:
    series_a = cached_price_series(asset_a, interval=interval, n_candles=n_candles)
    series_a = series_a.copy()
    series_a.index = ensure_utc_index(series_a.index)
    rows = []
    for coin in top_coins:
        if coin == asset_a:
            continue
        try:
            series_b = cached_price_series(coin, interval=interval, n_candles=n_candles)
            series_b = series_b.copy()
            series_b.index = ensure_utc_index(series_b.index)
            df_ab = pd.concat(
                [series_a.rename("a"), series_b.rename("b")],
                axis=1,
                join="inner",
            ).dropna()
            if len(df_ab) < 20:
                continue
            log_a = np.log(df_ab["a"])
            log_b = np.log(df_ab["b"])
            ret_a = log_a.diff().dropna()
            ret_b = log_b.diff().dropna()
            corr = float(ret_a.corr(ret_b))
            rows.append({"coin": coin, "correlation": corr})
        except Exception:
            continue

    df_corr = pd.DataFrame(rows)
    if not df_corr.empty:
        df_corr = df_corr.sort_values("correlation", ascending=False)
    return df_corr

def clear_caches() -> None:
    cached_ranked_universe.clear()
    cached_canonical_map.clear()
    cached_price_series.clear()
    cached_corr_with_universe.clear()
    cached_price_series_fast.clear()

# ================== FAVORITOS & POSITIONS HELPERS ==================
FAVORITES_PATH = DEFAULT_FAV_PATH

def normalize_pair_str(pair_str: str) -> Optional[Tuple[str, str]]:
    cleaned = pair_str.replace("/", " ").replace(",", " ").strip()
    parts = [p.strip() for p in cleaned.split() if p.strip()]
    if len(parts) != 2:
        return None
    return parts[0], parts[1]

def favorites_to_df(favs: List[Dict]) -> pd.DataFrame:
    if not favs:
        return pd.DataFrame(columns=["a", "b", "enabled", "tag", "notes"])
    return pd.DataFrame(favs)

def canonicalize_pair_tokens(token_a: str, token_b: str, canonical_map: Dict[str, str]) -> Tuple[Optional[str], Optional[str]]:
    a = canonicalize_symbol(token_a, canonical_map)
    b = canonicalize_symbol(token_b, canonical_map)
    return a, b

def load_favorites_state(canonical_map: Dict[str, str]) -> List[Dict]:
    if "favorites_pairs" not in st.session_state:
        st.session_state["favorites_pairs"] = load_favorites(FAVORITES_PATH)
    return st.session_state["favorites_pairs"]

def save_favorites_state(favs: List[Dict], canonical_map: Dict[str, str]) -> None:
    st.session_state["favorites_pairs"] = favs
    save_favorites(favs, FAVORITES_PATH)

def add_favorite_pair(a: str, b: str, canonical_map: Dict[str, str]) -> None:
    favs = load_favorites_state(canonical_map)
    favs.append({"a": a, "b": b, "enabled": True, "tag": "", "notes": ""})
    save_favorites_state(favs, canonical_map)

POSITION_COLUMNS = ["id", "a", "b", "direction", "opened_at", "entry_z", "notes", "enabled"]
DIRECTIONS = ["SHORT_A_LONG_B", "LONG_A_SHORT_B"]

def positions_to_df(positions: List[Dict]) -> pd.DataFrame:
    if not positions:
        return pd.DataFrame(columns=POSITION_COLUMNS)
    df = pd.DataFrame(positions)
    return df.reindex(columns=POSITION_COLUMNS)

def load_positions_state(canonical_map: Dict[str, str]) -> List[Dict]:
    if "active_positions" not in st.session_state:
        st.session_state["active_positions"] = load_positions(DEFAULT_ACTIVE_PATH)
    return st.session_state["active_positions"]

def save_positions_state(positions: List[Dict], canonical_map: Dict[str, str]) -> Tuple[List[Dict], List[str]]:
    st.session_state["active_positions"] = positions
    save_positions(positions, DEFAULT_ACTIVE_PATH)
    return positions, []

def load_universe_returns(coins: List[str], interval: str, n_candles: int, max_workers: int = 4) -> Tuple[Dict[str, pd.Series], List[str]]:
    returns_map: Dict[str, pd.Series] = {}
    errors: List[str] = []

    def load_coin(coin: str) -> Tuple[str, Optional[pd.Series]]:
        time.sleep(random.uniform(0.01, 0.1))  # Slight jitter to prevent burst
        try:
            series = fetch_candles_raw(coin, interval=interval, n_candles=n_candles)
            ret = np.log(series).diff().dropna()
            return coin, ret
        except Exception as exc:
            return coin, exc

    workers = min(max_workers, max(1, len(coins)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(load_coin, coin): coin for coin in coins}
        for fut in as_completed(future_map):
            coin, result = fut.result()
            if isinstance(result, Exception):
                errors.append(f"{coin}: {result}")
            elif result is None or result.empty:
                errors.append(f"{coin}: sem dados suficientes")
            else:
                returns_map[coin] = result
    return returns_map, errors

def generate_candidate_pairs(returns_map: Dict[str, pd.Series], corr_min: Optional[float] = None, top_k_per_asset: Optional[int] = None, max_pairs: Optional[int] = None) -> List[Dict[str, float]]:
    pairs: List[Dict[str, float]] = []
    coins = sorted(returns_map.keys())
    for i, a in enumerate(coins):
        for b in coins[i + 1 :]:
            corr = returns_map[a].corr(returns_map[b])
            if pd.isna(corr):
                continue
            pairs.append({"asset_a": a, "asset_b": b, "correlation": float(corr)})

    if corr_min is not None:
        pairs = [p for p in pairs if p["correlation"] >= corr_min]

    pairs = sorted(pairs, key=lambda x: x["correlation"], reverse=True)

    if top_k_per_asset is not None and top_k_per_asset > 0:
        counts: Dict[str, int] = {}
        selected: List[Dict[str, float]] = []
        for p in pairs:
            a, b = p["asset_a"], p["asset_b"]
            count_a = counts.get(a, 0)
            count_b = counts.get(b, 0)
            if count_a >= top_k_per_asset and count_b >= top_k_per_asset:
                continue
            selected.append(p)
            counts[a] = count_a + 1
            counts[b] = count_b + 1
        pairs = selected

    if max_pairs is not None and max_pairs > 0:
        pairs = pairs[:max_pairs]

    return pairs

def run_backtest_on_candidates(candidates: List[Dict[str, float]], interval: str, n_candles_bt: int, window: int, entry_z: float, exit_z: float, capital: float, risk_per_trade: float, do_coint: bool) -> Tuple[List[Dict[str, float]], List[str]]:
    results: List[Dict[str, float]] = []
    errors: List[str] = []

    for cand in candidates:
        a = cand["asset_a"]
        b = cand["asset_b"]
        try:
            series_a = cached_price_series(a, interval=interval, n_candles=n_candles_bt)
            series_b = cached_price_series(b, interval=interval, n_candles=n_candles_bt)
            metrics, ratio, zscore = compute_pair_metrics(
                series_a, series_b, window=window, entry_z=entry_z, interval=interval, do_coint=do_coint
            )
            stage1_corr = float(cand.get("correlation", metrics["correlation"]))
            backtest, trades_df, _ = backtest_zscore_strategy(
                ratio, zscore, entry_z=entry_z, exit_z=exit_z, capital=capital, risk_per_trade=risk_per_trade, interval=interval
            )
            if not backtest:
                continue

            results.append({
                "pair": f"{a}/{b}",
                "asset_a": a,
                "asset_b": b,
                "correlation": float(metrics["correlation"]),
                "corr_stage1": stage1_corr,
                "coint_pvalue": float(metrics["coint_pvalue"]),
                "beta": float(metrics["beta"]),
                "half_life_h": float(metrics["half_life_hours"]),
                "total_return": float(backtest["total_return"]),
                "max_drawdown": float(backtest["max_drawdown"]),
                "win_rate": float(backtest["win_rate"]),
                "avg_trade_return": float(backtest["avg_trade_return"]),
                "sharpe": float(backtest["sharpe"]),
                "n_trades": int(backtest["n_trades"]),
                "avg_holding_hours": float(backtest["avg_holding_hours"]),
            })
        except Exception as exc:
            errors.append(f"{a}/{b}: {exc}")
            continue

    return results, errors

# ================== RENDER TABS ==================

def render_pair_tab(
    top_coins: List[str],
    interval: str,
    corr_min: float,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
    rank_selection_str: str,
    canonical_map: Dict[str, str],
) -> None:
    st.subheader("Backtest Par")
    st.caption("Selecao manual A/B, correlacao sob demanda e backtest.")

    col_select = st.columns(2)
    with col_select[0]:
        asset_a = st.selectbox("Ativo A (lado long do par)", top_coins, index=0, key="pair_asset_a")

    corr_controls = st.columns(3)
    with corr_controls[0]:
        n_candles_corr_pair = st.number_input(
            "n_candles_corr (triagem)",
            min_value=100,
            max_value=10000,
            value=DEFAULT_N_CANDLES_CORR,
            step=50,
            key="pair_corr_candles",
        )
    with corr_controls[1]:
        do_corr_filter = st.checkbox("Filtrar B por correlacao", value=False, key="pair_do_corr")
    with corr_controls[2]:
        calc_corr = st.button(
            "Calcular correlacoes",
            use_container_width=True,
            disabled=not do_corr_filter,
            key="pair_calc_corr",
        )

    corr_df = None
    if do_corr_filter and calc_corr:
        with st.spinner("Calculando correlacoes..."):
            try:
                corr_df = cached_corr_with_universe(
                    asset_a, top_coins, interval=interval, n_candles=n_candles_corr_pair
                )
                st.session_state["pair_corr_cache"] = {
                    "asset_a": asset_a,
                    "interval": interval,
                    "rank_selection": rank_selection_str,
                    "n_candles": n_candles_corr_pair,
                    "df": corr_df,
                }
            except Exception as e:
                st.error(f"Erro ao calcular correlacoes para o Ativo A: {e}")
    elif do_corr_filter:
        cache = st.session_state.get("pair_corr_cache")
        if (
            cache
            and cache.get("asset_a") == asset_a
            and cache.get("interval") == interval
            and cache.get("rank_selection") == rank_selection_str
            and cache.get("n_candles") == n_candles_corr_pair
        ):
            corr_df = cache.get("df")

    available_b = [c for c in top_coins if c != asset_a]
    if do_corr_filter:
        if corr_df is None:
            st.info("Clique em 'Calcular correlacoes' para aplicar o filtro de B.")
            options_b = available_b
        elif corr_df.empty:
            st.warning("Nao foi possivel calcular correlacao com os demais perps.")
            options_b = available_b
        else:
            filtered_df = corr_df[corr_df["correlation"] >= corr_min]
            if filtered_df.empty:
                st.warning(f"Nenhum ativo B com correlacao >= {corr_min:.2f}.")
                options_b = corr_df["coin"].tolist()
            else:
                options_b = filtered_df["coin"].tolist()
    else:
        options_b = available_b

    with col_select[1]:
        asset_b = st.selectbox(
            "Ativo B (lado short do par)",
            options_b if options_b else top_coins,
            index=0,
            key="pair_asset_b",
        )
        if st.button("⭐ Favoritar este par", use_container_width=True, key="fav_btn_pair"):
            add_favorite_pair(asset_a, asset_b, canonical_map)
            st.toast(f"Par {asset_a}/{asset_b} adicionado aos favoritos!", icon="⭐")

    if corr_df is not None and not corr_df.empty:
        with st.expander(f"Ver correlacoes de {asset_a} com o universo selecionado"):
            st.dataframe(corr_df.style.format({"correlation": "{:.2f}"}))

    try:
        series_a = cached_price_series(asset_a, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
        series_b = cached_price_series(asset_b, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
    except Exception as e:
        st.error(f"Erro ao carregar candles: {e}")
        return

    try:
        metrics, ratio, zscore = compute_pair_metrics(
            series_a, series_b, window=window, entry_z=entry_z, interval=interval
        )
    except Exception as e:
        st.error(f"Erro ao calcular metricas do par: {e}")
        return

    backtest, trades_df, equity_curve = backtest_zscore_strategy(
        ratio, zscore, entry_z=entry_z, exit_z=exit_z, capital=capital, risk_per_trade=risk_per_trade, interval=interval
    )

    st.subheader(f"Resumo do par: {asset_a} / {asset_b}")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Correlacao", f"{metrics['correlation']:.2f}")
    m2.metric("Coint p-value", f"{metrics['coint_pvalue']:.3f}")
    m3.metric("Beta", f"{metrics['beta']:.2f}")
    m4.metric("Z-score", f"{metrics['current_zscore']:.2f}")
    m5.metric("Vol", f"{metrics['volatility']:.4f}")
    m6.metric("Half-life (h)", f"{metrics['half_life_hours']:.2f}")

    if backtest:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Retorno Total", f"{backtest['total_return']*100:.1f}%")
        b2.metric("Max Drawdown", f"{backtest['max_drawdown']*100:.1f}%")
        b3.metric("Win Rate", f"{backtest['win_rate']*100:.1f}%")
        b4.metric("Avg Trade", f"{backtest['avg_trade_return']*100:.2f}%")
        b5.metric("Sharpe", f"{backtest['sharpe']:.2f}")

    st.markdown("### Visuais do par selecionado")
    tab_price, tab_z, tab_backtest = st.tabs(["Preco x ratio", "Z-score & distribuicao", "Equity / drawdown"])

    with tab_price:
        col_price, col_ratio = st.columns(2)
        with col_price:
            base_a = series_a.dropna()
            base_b = series_b.dropna()
            norm_a = series_a / base_a.iloc[0] if not base_a.empty else series_a
            norm_b = series_b / base_b.iloc[0] if not base_b.empty else series_b
            df_norm = pd.concat({f"{asset_a} (norm)": norm_a, f"{asset_b} (norm)": norm_b}, axis=1).dropna().reset_index().rename(columns={"index": "time"})
            norm_chart = alt.Chart(df_norm).transform_fold(list(df_norm.columns[1:]), as_=["asset", "value"]).mark_line().encode(
                x="time:T", y="value:Q", color="asset:N", tooltip=["time:T", "asset:N", "value:Q"]
            ).properties(height=320)
            st.altair_chart(norm_chart.interactive(), use_container_width=True)
        with col_ratio:
            df_ratio = ratio.to_frame(name="pair_ratio").dropna().reset_index()
            ratio_chart = alt.Chart(df_ratio).mark_line(color=PALETTE["accent"]).encode(
                x="time:T", y="pair_ratio:Q", tooltip=["time:T", "pair_ratio:Q"]
            ).properties(height=320)
            st.altair_chart(ratio_chart.interactive(), use_container_width=True)

    with tab_z:
        df_z = zscore.to_frame(name="zscore").dropna().reset_index()
        base_z = alt.Chart(df_z).encode(x="time:T")
        z_line = base_z.mark_line(color=PALETTE["accent"]).encode(y="zscore:Q")
        thresholds = alt.Chart(pd.DataFrame({"level": [entry_z, -entry_z, exit_z, -exit_z]})).mark_rule(strokeDash=[6, 4], color=PALETTE["accent_alt"]).encode(y="level:Q")
        st.altair_chart((z_line + thresholds).interactive(), use_container_width=True)

    with tab_backtest:
        if equity_curve is not None and not equity_curve.empty:
            eq_df = equity_curve.rename("equity").reset_index().rename(columns={"index": "time"})
            st.altair_chart(alt.Chart(eq_df).mark_area(opacity=0.8, color=PALETTE["accent"]).encode(x="time:T", y="equity:Q", tooltip=["time:T", "equity:Q"]).properties(height=280).interactive(), use_container_width=True)

def render_universe_tab(
    top_coins: List[str],
    interval: str,
    corr_min: float,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
) -> None:
    st.subheader("Backtest Universo (2 estagios)")
    st.markdown("#### Estagio 1 — triagem")
    tri_col1, tri_col2, tri_col3, tri_col4, tri_col5 = st.columns(5)
    n_candles_corr_uni = tri_col1.number_input("n_candles_corr", 100, 10000, DEFAULT_N_CANDLES_CORR, 100)
    corr_min_stage1 = tri_col2.slider("Corr minima (triagem)", 0.0, 1.0, float(corr_min), 0.01)
    top_k_per_asset = tri_col3.number_input("Top K por ativo", 0, 50, 3)
    max_pairs = tri_col4.number_input("Cap max de pares", 1, 2000, 120)
    max_workers_uni = tri_col5.number_input("Workers", 1, 16, 4, help="Reduza se tiver erros 429")

    st.markdown("#### Estagio 2 — backtest")
    bt_col1, bt_col2 = st.columns(2)
    n_candles_bt_uni = bt_col1.number_input("n_candles_bt", 500, 20000, DEFAULT_N_CANDLES_BT, 500)
    do_coint_uni = bt_col2.checkbox("Calcular cointegration", value=True)

    if st.button("Rodar ranking do universo", use_container_width=True):
        with st.spinner("Estagio 1: baixando precos e calculando matriz de correlacao..."):
            returns_map, errors_stage1 = load_universe_returns(top_coins, interval, n_candles_corr_uni, max_workers=max_workers_uni)

        if not returns_map:
            st.error("Nenhum ativo com dados suficientes.")
            return

        candidates = generate_candidate_pairs(
            returns_map, corr_min=corr_min_stage1, top_k_per_asset=top_k_per_asset, max_pairs=max_pairs
        )
        st.info(f"Triagem pronta: {len(candidates)} pares candidatos.")

        with st.spinner("Estagio 2: rodando backtests completos..."):
            uni_results, errors_stage2 = run_backtest_on_candidates(
                candidates, interval, n_candles_bt_uni, window, entry_z, exit_z, capital, risk_per_trade, do_coint_uni
            )

        if not uni_results:
            st.info("Nenhum resultado de backtest.")
            return

        result_df = pd.DataFrame(uni_results).sort_values("sharpe", ascending=False)
        st.dataframe(result_df.style.format({"correlation": "{:.2f}", "sharpe": "{:.2f}", "total_return": "{:.1%}"}))

def backtest_favorite_pairs(
    favs: List[Dict],
    canonical_map: Dict[str, str],
    interval: str,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
    n_candles_bt: int = DEFAULT_N_CANDLES_BT,
    do_coint: bool = True,
) -> Tuple[List[Dict[str, float]], List[str]]:
    """
    Backtests all enabled favorite pairs and returns results with metrics.
    """
    results: List[Dict[str, float]] = []
    errors: List[str] = []
    
    enabled_favs = [f for f in favs if f.get("enabled", True)]
    
    if not enabled_favs:
        return results, ["Nenhum favorito habilitado para backtest."]
    
    for fav in enabled_favs:
        a_raw = fav.get("a", "").strip()
        b_raw = fav.get("b", "").strip()
        
        if not a_raw or not b_raw:
            errors.append(f"Par invalido: {a_raw}/{b_raw}")
            continue
        
        a, b = canonicalize_pair_tokens(a_raw, b_raw, canonical_map)
        
        if not a or not b:
            errors.append(f"Nao conseguiu canonicalizar: {a_raw}/{b_raw}")
            continue
        
        try:
            series_a = cached_price_series(a, interval=interval, n_candles=n_candles_bt)
            series_b = cached_price_series(b, interval=interval, n_candles=n_candles_bt)
            
            metrics, ratio, zscore = compute_pair_metrics(
                series_a, series_b, window=window, entry_z=entry_z, interval=interval, do_coint=do_coint
            )
            
            backtest, trades_df, _ = backtest_zscore_strategy(
                ratio, zscore, entry_z=entry_z, exit_z=exit_z, 
                capital=capital, risk_per_trade=risk_per_trade, interval=interval
            )
            
            if not backtest:
                errors.append(f"{a}/{b}: Backtest sem resultados")
                continue
            
            results.append({
                "pair": f"{a}/{b}",
                "asset_a": a,
                "asset_b": b,
                "correlation": float(metrics["correlation"]),
                "coint_pvalue": float(metrics["coint_pvalue"]),
                "beta": float(metrics["beta"]),
                "half_life_h": float(metrics["half_life_hours"]),
                "total_return": float(backtest["total_return"]),
                "max_drawdown": float(backtest["max_drawdown"]),
                "win_rate": float(backtest["win_rate"]),
                "avg_trade_return": float(backtest["avg_trade_return"]),
                "sharpe": float(backtest["sharpe"]),
                "n_trades": int(backtest["n_trades"]),
                "avg_holding_hours": float(backtest["avg_holding_hours"]),
            })
        except Exception as exc:
            errors.append(f"{a}/{b}: {str(exc)}")
            continue
    
    return results, errors

def render_signals_tab(
    top_coins: List[str],
    interval: str,
    window: int,
    entry_z: float,
    canonical_map: Dict[str, str],
) -> None:
    st.subheader("Sinais Ativos")
    
    # --- Quick Scan for Selected Universe ---
    st.markdown("#### Scanner Rápido (Universo Selecionado)")
    if st.button("Escanear Universo Selecionado Agora", use_container_width=True):
        scan_rows = []
        # We need a reference asset to scan against. 
        # In app.py logic, it scans B against a selected A.
        # Here we might want to scan all pairs in the universe? That's too heavy (N*N).
        # Let's stick to the Favorites logic for the main signal scanner, 
        # but maybe allow a quick scan of "Top 1 vs Rest" or similar?
        # For now, let's just replicate the Favorites scanner which is the main feature.
        pass

    # --- Favorites Scanner ---
    favs = load_favorites_state(canonical_map)
    
    with st.expander("➕ Adicionar pares em lote", expanded=False):
        new_pairs_text = st.text_area("Insira pares (BTC/ETH)", height=100)
        if st.button("Adicionar Lista"):
            lines = [l.strip() for l in new_pairs_text.splitlines() if l.strip()]
            for line in lines:
                norm = normalize_pair_str(line)
                if norm:
                    a, b = canonicalize_pair_tokens(norm[0], norm[1], canonical_map)
                    if a and b:
                        favs.append({"a": a, "b": b, "enabled": True})
            save_favorites_state(favs, canonical_map)
            st.toast("Pares adicionados.", icon="✅")

    st.markdown("#### Favoritos")
    df_fav = favorites_to_df(favs)
    edited_df = st.data_editor(df_fav, use_container_width=True, num_rows="dynamic", key="fav_editor_bt")
    if st.button("Salvar Favoritos"):
        save_favorites_state(edited_df.to_dict(orient="records"), canonical_map)
        st.toast("Salvo.", icon="💾")

    if st.button("Checar Sinais (Favoritos)", use_container_width=True):
        enabled = [f for f in favs if f.get("enabled", True)]
        if not enabled:
            st.info("Nenhum favorito habilitado.")
            return
        
        # Re-implement scan logic inline or import
        # Using the logic from app.py's scan_favorite_signals
        normalized_pairs = []
        for fav in enabled:
            a, b = canonicalize_pair_tokens(fav["a"], fav["b"], canonical_map)
            if a and b:
                normalized_pairs.append({"a": a, "b": b})
        
        symbols = sorted({p["a"] for p in normalized_pairs} | {p["b"] for p in normalized_pairs})
        series_map, _ = fetch_prices_for_assets(symbols, interval, DEFAULT_N_CANDLES_BT)
        
        rows = []
        for pair in normalized_pairs:
            a, b = pair["a"], pair["b"]
            res = compute_signal_for_pair(a, b, series_map, window, entry_z, interval)
            if res.get("status") == "ok":
                rows.append(res)
        
        if rows:
            df_sig = pd.DataFrame(rows).sort_values("abs_z", ascending=False)
            st.dataframe(df_sig.style.format({"z": "{:.2f}", "corr": "{:.2f}"}))
        else:
            st.info("Sem sinais.")

def render_favorites_backtest_tab(
    interval: str,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
    canonical_map: Dict[str, str],
) -> None:
    st.subheader("Backtest Favoritos")
    st.caption("Rode backtests de todos os pares favoritos com metricas completas.")
    
    favs = load_favorites_state(canonical_map)
    
    with st.expander("➕ Adicionar pares em lote", expanded=False):
        new_pairs_text = st.text_area("Insira pares (BTC/ETH)", height=100, key="fav_bt_new_pairs")
        if st.button("Adicionar Lista", key="fav_bt_add_list"):
            lines = [l.strip() for l in new_pairs_text.splitlines() if l.strip()]
            for line in lines:
                norm = normalize_pair_str(line)
                if norm:
                    a, b = canonicalize_pair_tokens(norm[0], norm[1], canonical_map)
                    if a and b:
                        favs.append({"a": a, "b": b, "enabled": True})
            save_favorites_state(favs, canonical_map)
            st.toast("Pares adicionados.", icon="✅")
    
    st.markdown("#### Lista de Favoritos")
    df_fav = favorites_to_df(favs)
    edited_df = st.data_editor(df_fav, use_container_width=True, num_rows="dynamic", key="fav_bt_editor")
    if st.button("Salvar Favoritos", key="fav_bt_save"):
        save_favorites_state(edited_df.to_dict(orient="records"), canonical_map)
        st.toast("Salvo.", icon="💾")
    
    st.divider()
    
    col_candles, col_coint, col_run = st.columns(3)
    with col_candles:
        n_candles_bt = st.number_input("n_candles_bt", 500, 20000, DEFAULT_N_CANDLES_BT, 500, key="fav_bt_candles")
    with col_coint:
        do_coint = st.checkbox("Cointegração", value=True, key="fav_bt_coint")
    with col_run:
        run_backtest = st.button("Rodar Backtest (Favoritos)", use_container_width=True, key="fav_bt_run")
    
    if run_backtest:
        with st.spinner("Rodando backtests dos favoritos..."):
            results, errors = backtest_favorite_pairs(
                favs,
                canonical_map,
                interval=interval,
                window=window,
                entry_z=entry_z,
                exit_z=exit_z,
                capital=capital,
                risk_per_trade=risk_per_trade,
                n_candles_bt=n_candles_bt,
                do_coint=do_coint,
            )
        
        if errors:
            with st.expander("⚠️ Erros"):
                for err in errors:
                    st.warning(err)
        
        if results:
            result_df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
            st.dataframe(
                result_df.style.format({
                    "correlation": "{:.2f}",
                    "coint_pvalue": "{:.4f}",
                    "beta": "{:.2f}",
                    "half_life_h": "{:.1f}",
                    "total_return": "{:.1%}",
                    "max_drawdown": "{:.1%}",
                    "win_rate": "{:.1%}",
                    "avg_trade_return": "{:.2%}",
                    "sharpe": "{:.2f}",
                    "avg_holding_hours": "{:.1f}",
                }),
                use_container_width=True,
            )
        else:
            st.info("Nenhum resultado de backtest.")

def main():
    try:
        ranked_universe = cached_ranked_universe()
        canonical_map = cached_canonical_map()
    except Exception as e:
        st.error(f"Erro ao carregar dados: {e}")
        return

    total_perps = len(ranked_universe)
    max_rank = max(1, total_perps)

    with st.sidebar:
        st.title("📈 Backtest Pro")
        st.markdown("---")
        
        if st.button("Refresh Data", use_container_width=True):
            clear_caches()
            st.rerun()

        st.header("Universo")
        # --- NEW FEATURE: Flexible Range Selection ---
        rank_range_str = st.text_input(
            "Rank Ranges (e.g. 1-10, 30-50)",
            value="1-50",
            help="Selecione faixas de ranks separadas por virgula."
        )
        
        selected_ranks = parse_rank_ranges(rank_range_str, max_rank)
        if not selected_ranks:
            st.error("Selecao de ranks invalida.")
            return
            
        st.caption(f"Selecionados {len(selected_ranks)} ativos de {total_perps}.")

        st.divider()
        st.header("Configuracao")
        interval = st.selectbox("Intervalo", ["1h", "4h", "15m"], index=0)
        capital = st.number_input("Capital", 1000.0, 1000000.0, 10000.0, 1000.0)

        with st.expander("⚙️ Parametros", expanded=False):
            corr_min = st.slider("Corr Min", 0.0, 1.0, 0.85, 0.01)
            window = st.slider("Window", 50, 500, 200, 25)
            entry_z = st.slider("Entry Z", 1.0, 3.0, 2.0, 0.1)
            exit_z = st.slider("Exit Z", 0.0, 1.5, 0.5, 0.1)
            risk_per_trade = st.slider("Risk %", 0.05, 1.0, 0.2, 0.05)

    # Filter Universe based on selection
    # ranks are 1-based, iloc is 0-based
    indices = [r - 1 for r in selected_ranks]
    top_coins = ranked_universe.iloc[indices]["coin"].tolist()

    tab_pair, tab_universe, tab_favorites_bt, tab_signals = st.tabs(["Backtest Par", "Backtest Universo", "Backtest Favoritos", "Sinais"])

    with tab_pair:
        render_pair_tab(
            top_coins, interval, corr_min, window, entry_z, exit_z, capital, risk_per_trade,
            rank_selection_str=rank_range_str, canonical_map=canonical_map
        )

    with tab_universe:
        render_universe_tab(
            top_coins, interval, corr_min, window, entry_z, exit_z, capital, risk_per_trade
        )
    
    with tab_favorites_bt:
        render_favorites_backtest_tab(
            interval, window, entry_z, exit_z, capital, risk_per_trade, canonical_map
        )

    with tab_signals:
        render_signals_tab(
            top_coins, interval, window, entry_z, canonical_map
        )

if __name__ == "__main__":
    main()
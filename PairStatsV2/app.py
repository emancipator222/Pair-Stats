import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover - optional dependency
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


@st.cache_resource(show_spinner=False)
def get_requests_session() -> requests.Session:
    """
    Session reutilizavel para HTTP keep-alive.
    """
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_ranked_universe() -> pd.DataFrame:
    """
    Retorna um DataFrame com todos os perps ordenados por volume notional 24h
    e um rank (1 = mais negociado).
    """
    return get_ranked_universe_df()


def fetch_candles(coin: str, interval: str = "1h", n_candles: int = DEFAULT_N_CANDLES_BT) -> pd.DataFrame:
    """
    Busca ate n_candles candles recentes de um perp na Hyperliquid.
    Usa o endpoint info com type=candleSnapshot.
    """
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
    """
    Backtest de mean reversion no pair ratio:
    - Entra SHORT ratio quando z > entry_z
    - Entra LONG ratio quando z < -entry_z
    - Sai quando |z| < exit_z

    `capital` e o capital inicial do portfolio.
    `risk_per_trade` e a fracao do capital alocada em cada nova posicao.

    Retorna (summary_dict, trades_df, equity_series).
    """
    df = pd.concat({"ratio": ratio, "z": zscore}, axis=1).dropna()
    if df.empty:
        return {}, pd.DataFrame(), pd.Series(dtype=float)

    bar_hours = INTERVAL_MS[interval] / 3600000.0

    position = 0  # -1 short ratio, +1 long ratio, 0 flat
    entry_ratio = None
    entry_zscore = None
    entry_time = None
    entry_index = None
    notional = 0.0  # tamanho da posicao em "USD sintetico"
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

        # Mark-to-market na posicao atual
        if position != 0 and notional > 0:
            ret = position * (r / prev_ratio - 1.0)
            pnl = notional * ret
            equity += pnl

        equity_curve.append(equity)

        # Logica de entrada / saida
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


# ================== STREAMLIT DASHBOARD ==================

st.set_page_config(
    page_title="Hyperliquid Pair Stats (Agent Pear style)",
    layout="wide",
)
inject_custom_style()


@st.cache_data(ttl=600)
def cached_ranked_universe() -> pd.DataFrame:
    """
    DataFrame com ranks por volume notional (cache para evitar re-download).
    """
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
    """
    Calcula a correlacao de log-returns do ativo A com todos os outros
    perps do universo selecionado.
    """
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
    """
    Limpa caches de dados para forcar refresh manual/automatico.
    """
    cached_ranked_universe.clear()
    cached_canonical_map.clear()
    cached_price_series.clear()
    cached_corr_with_universe.clear()
    cached_price_series_fast.clear()


# ================== FAVORITOS ==================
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


def canonicalize_pair_tokens(
    token_a: str,
    token_b: str,
    canonical_map: Dict[str, str],
) -> Tuple[Optional[str], Optional[str]]:
    a = canonicalize_symbol(token_a, canonical_map)
    b = canonicalize_symbol(token_b, canonical_map)
    return a, b


def canonicalize_favorites(
    favs: List[Dict],
    canonical_map: Dict[str, str],
) -> Tuple[List[Dict], List[str]]:
    normalized: List[Dict] = []
    unknown: List[str] = []
    for fav in favs:
        raw_a = str(fav.get("a", "")).strip()
        raw_b = str(fav.get("b", "")).strip()
        if not raw_a or not raw_b:
            continue
        a = canonicalize_symbol(raw_a, canonical_map)
        b = canonicalize_symbol(raw_b, canonical_map)
        if not a or not b:
            unknown.append(f"{raw_a}/{raw_b}")
        normalized.append(
            {
                "a": a or raw_a,
                "b": b or raw_b,
                "enabled": bool(fav.get("enabled", True)),
                "tag": fav.get("tag", "") or "",
                "notes": fav.get("notes", "") or "",
            }
        )
    return dedup_favorites(normalized), unknown


def load_favorites_state(canonical_map: Dict[str, str]) -> List[Dict]:
    if "favorites_pairs" not in st.session_state:
        favs, _ = canonicalize_favorites(load_favorites(FAVORITES_PATH), canonical_map)
        st.session_state["favorites_pairs"] = favs
    return st.session_state["favorites_pairs"]


def save_favorites_state(favs: List[Dict], canonical_map: Dict[str, str]) -> None:
    favs, _ = canonicalize_favorites(favs, canonical_map)
    st.session_state["favorites_pairs"] = favs
    save_favorites(favs, FAVORITES_PATH)


def add_favorite_pair(
    a: str,
    b: str,
    canonical_map: Dict[str, str],
    tag: str = "",
    notes: str = "",
) -> None:
    a_norm = canonicalize_symbol(a, canonical_map) or a.strip()
    b_norm = canonicalize_symbol(b, canonical_map) or b.strip()
    favs = load_favorites_state(canonical_map)
    favs.append({"a": a_norm, "b": b_norm, "enabled": True, "tag": tag, "notes": notes})
    save_favorites_state(favs, canonical_map)


# ================== POSICOES ATIVAS ==================
POSITION_COLUMNS = ["id", "a", "b", "direction", "opened_at", "entry_z", "notes", "enabled"]
DIRECTIONS = ["SHORT_A_LONG_B", "LONG_A_SHORT_B"]


def positions_to_df(positions: List[Dict]) -> pd.DataFrame:
    if not positions:
        return pd.DataFrame(columns=POSITION_COLUMNS)
    df = pd.DataFrame(positions)
    return df.reindex(columns=POSITION_COLUMNS)


def normalize_positions(
    positions: List[Dict],
    canonical_map: Dict[str, str],
) -> Tuple[List[Dict], List[str]]:
    normalized: List[Dict] = []
    unknown: List[str] = []
    for pos in positions:
        raw_a = str(pos.get("a", "")).strip()
        raw_b = str(pos.get("b", "")).strip()
        a = canonicalize_symbol(raw_a, canonical_map)
        b = canonicalize_symbol(raw_b, canonical_map)
        if not a or not b:
            unknown.append(f"{raw_a}/{raw_b}")
        opened_at = str(pos.get("opened_at", "")).strip()
        if not opened_at:
            opened_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        direction = str(pos.get("direction", "")).strip().upper() or DIRECTIONS[0]
        if direction not in DIRECTIONS:
            direction = DIRECTIONS[0]
        entry_z = pos.get("entry_z", None)
        try:
            entry_z = float(entry_z)
        except Exception:
            entry_z = None
        normalized.append(
            {
                "id": pos.get("id") or str(uuid4()),
                "a": a or raw_a,
                "b": b or raw_b,
                "direction": direction,
                "opened_at": opened_at,
                "entry_z": entry_z,
                "notes": pos.get("notes", "") or "",
                "enabled": bool(pos.get("enabled", True)),
            }
        )
    return normalized, unknown


def load_positions_state(canonical_map: Dict[str, str]) -> List[Dict]:
    if "active_positions" not in st.session_state:
        positions, _ = normalize_positions(load_positions(DEFAULT_ACTIVE_PATH), canonical_map)
        st.session_state["active_positions"] = positions
    return st.session_state["active_positions"]


def save_positions_state(positions: List[Dict], canonical_map: Dict[str, str]) -> Tuple[List[Dict], List[str]]:
    normalized, unknown = normalize_positions(positions, canonical_map)
    st.session_state["active_positions"] = normalized
    if not unknown:
        save_positions(normalized, DEFAULT_ACTIVE_PATH)
    return normalized, unknown


def load_universe_returns(
    coins: List[str],
    interval: str,
    n_candles: int,
    max_workers: int = 4,
) -> Tuple[Dict[str, pd.Series], List[str]]:
    """
    Baixa log-returns do universo (corte curto) com paralelismo leve.
    """
    returns_map: Dict[str, pd.Series] = {}
    errors: List[str] = []

    def load_coin(coin: str) -> Tuple[str, Optional[pd.Series]]:
        time.sleep(random.uniform(0.01, 0.1))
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


# ================== SINAIS ATIVOS ==================
def fetch_prices_for_assets_cached(
    assets: List[str],
    interval: str,
    n_candles: int,
    max_workers: int = 6,
) -> Tuple[Dict[str, pd.Series], List[Dict]]:
    return fetch_prices_for_assets(
        assets,
        interval=interval,
        n_candles=n_candles,
        max_workers=max_workers,
    )


def scan_favorite_signals(
    favorites: List[Dict],
    interval: str,
    window: int,
    entry_z: float,
    canonical_map: Dict[str, str],
    use_log: bool = DEFAULT_USE_LOG,
    ddof: int = DEFAULT_ROLLING_DDOF,
    n_candles: int = DEFAULT_N_CANDLES_BT,
) -> Tuple[pd.DataFrame, List[Dict]]:
    enabled_pairs = [f for f in favorites if f.get("enabled", True)]
    normalized_pairs: List[Dict] = []
    failures: List[Dict] = []

    for fav in enabled_pairs:
        raw_a = str(fav.get("a", "")).strip()
        raw_b = str(fav.get("b", "")).strip()
        if not raw_a or not raw_b:
            continue
        a, b = canonicalize_pair_tokens(raw_a, raw_b, canonical_map)
        if not a or not b:
            missing = [token for token, canon in [(raw_a, a), (raw_b, b)] if canon is None]
            failures.append(
                {
                    "asset": "",
                    "pair": f"{raw_a}/{raw_b}",
                    "reason": "unknown_symbol",
                    "details": f"Unknown: {', '.join(missing)}",
                }
            )
            continue
        normalized_pairs.append(
            {
                "a": a,
                "b": b,
                "tag": fav.get("tag", ""),
                "notes": fav.get("notes", ""),
            }
        )

    symbols = sorted({p["a"] for p in normalized_pairs} | {p["b"] for p in normalized_pairs})
    if symbols:
        series_map, fetch_failures = fetch_prices_for_assets_cached(
            symbols,
            interval=interval,
            n_candles=n_candles,
            max_workers=6,
        )
        failures.extend(fetch_failures)
    else:
        series_map = {}

    rows = []
    for fav in normalized_pairs:
        a = fav["a"]
        b = fav["b"]
        res = compute_signal_for_pair(
            a,
            b,
            series_map=series_map,
            window=window,
            entry_z=entry_z,
            interval=interval,
            use_log=use_log,
            ddof=ddof,
        )
        if res.get("status") != "ok":
            failures.append(
                {
                    "asset": "",
                    "pair": f"{a}/{b}",
                    "reason": res.get("status"),
                    "details": res.get("details", ""),
                }
            )
            continue
        rows.append(
            {
                "A": a,
                "B": b,
                "pair": f"{a}/{b}",
                "z": res["z"],
                "abs_z": res["abs_z"],
                "beta": res["beta"],
                "corr": res["corr"],
                "half_life_h": res["half_life_h"],
                "signal": res["signal"],
                "updated_at": res["updated_at"],
                "last_candle_ts": res.get("last_candle_ts"),
                "tag": fav.get("tag", ""),
                "notes": fav.get("notes", ""),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        if "updated_at" in df.columns:
            df["updated_at"] = ensure_utc_col(df["updated_at"])
        if "last_candle_ts" in df.columns:
            df["last_candle_ts"] = ensure_utc_col(df["last_candle_ts"])
        df = df.sort_values("abs_z", ascending=False)
    return df, failures


def build_signal_ctx(
    signals_df: pd.DataFrame,
    interval: str,
    window: int,
    n_candles: int,
    use_log: bool,
    ddof: int,
) -> Dict[str, Dict]:
    ctx_map: Dict[str, Dict] = {}
    if signals_df is None or signals_df.empty:
        return ctx_map

    def safe_float(value) -> float:
        try:
            return float(value)
        except Exception:
            return float("nan")

    for _, row in signals_df.iterrows():
        pair_key = str(row.get("pair", "")).strip()
        if not pair_key:
            continue
        ctx_map[pair_key] = {
            "A": row.get("A"),
            "B": row.get("B"),
            "interval": interval,
            "window": int(window),
            "n_candles": int(n_candles),
            "use_log": bool(use_log),
            "ddof": int(ddof),
            "beta": safe_float(row.get("beta")),
            "corr": safe_float(row.get("corr")),
            "half_life_h": safe_float(row.get("half_life_h")),
            "updated_at": ensure_utc(row.get("updated_at")),
            "last_candle_ts": ensure_utc(row.get("last_candle_ts")),
            "z": safe_float(row.get("z")),
        }
    return ctx_map


def generate_candidate_pairs(
    returns_map: Dict[str, pd.Series],
    corr_min: Optional[float] = None,
    top_k_per_asset: Optional[int] = None,
    max_pairs: Optional[int] = None,
) -> List[Dict[str, float]]:
    """
    Gera pares candidatos a partir da matriz de correlacao dos log-returns.
    """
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


def run_backtest_on_candidates(
    candidates: List[Dict[str, float]],
    interval: str,
    n_candles_bt: int,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
    do_coint: bool,
) -> Tuple[List[Dict[str, float]], List[str]]:
    """
    Roda o backtest completo em cima dos pares candidatos.
    """
    results: List[Dict[str, float]] = []
    errors: List[str] = []

    for cand in candidates:
        a = cand["asset_a"]
        b = cand["asset_b"]
        try:
            series_a = cached_price_series(a, interval=interval, n_candles=n_candles_bt)
            series_b = cached_price_series(b, interval=interval, n_candles=n_candles_bt)
            metrics, ratio, zscore = compute_pair_metrics(
                series_a,
                series_b,
                window=window,
                entry_z=entry_z,
                interval=interval,
                do_coint=do_coint,
            )
            stage1_corr = float(cand.get("correlation", metrics["correlation"]))
            backtest, trades_df, _ = backtest_zscore_strategy(
                ratio,
                zscore,
                entry_z=entry_z,
                exit_z=exit_z,
                capital=capital,
                risk_per_trade=risk_per_trade,
                interval=interval,
            )
            if not backtest:
                continue

            results.append(
                {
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
                }
            )
        except Exception as exc:
            errors.append(f"{a}/{b}: {exc}")
            continue

    return results, errors


def add_composite_score(
    df: pd.DataFrame,
    win_rate_w: float,
    sharpe_w: float,
    max_dd_w: float,
    hold_w: float,
    corr_w: float,
    pvalue_w: float,
) -> pd.DataFrame:
    """
    Score simples (0-1) com normalizacao min-max por coluna.
    Pesos positivos melhoram a metrica; pesos negativos penalizam.
    """

    def norm_col(series: pd.Series, invert: bool = False) -> pd.Series:
        series = series.replace([np.inf, -np.inf], np.nan)
        if invert:
            series = -series
        valid = series.dropna()
        if valid.empty:
            return pd.Series(np.nan, index=series.index)
        min_v, max_v = valid.min(), valid.max()
        if max_v == min_v:
            return pd.Series(0.5, index=series.index)
        return ((series - min_v) / (max_v - min_v)).clip(0, 1)

    score = pd.Series(0.0, index=df.index)
    score = score.add(norm_col(df.get("win_rate", pd.Series()), invert=False).fillna(0) * win_rate_w, fill_value=0)
    score = score.add(norm_col(df.get("sharpe", pd.Series()), invert=False).fillna(0) * sharpe_w, fill_value=0)
    score = score.add(norm_col(df.get("max_drawdown", pd.Series()), invert=True).fillna(0) * max_dd_w, fill_value=0)
    score = score.add(norm_col(df.get("avg_holding_hours", pd.Series()), invert=True).fillna(0) * hold_w, fill_value=0)
    score = score.add(norm_col(df.get("correlation", pd.Series()), invert=False).fillna(0) * corr_w, fill_value=0)
    if "coint_pvalue" in df.columns:
        # Bonus para p-value baixo
        score = score.add(norm_col(1 - df["coint_pvalue"], invert=False).fillna(0) * pvalue_w, fill_value=0)

    df = df.copy()
    df["score"] = score
    return df


def _legacy_main():
    capital = 10_000.0
    risk_per_trade = 0.2

    try:
        ranked_universe = cached_ranked_universe()
        canonical_map = cached_canonical_map()
    except Exception as e:
        st.error(f"Erro ao carregar perps da Hyperliquid: {e}")
        return

    total_perps = len(ranked_universe)
    if total_perps == 0:
        st.error("API nao retornou perps para montar o universo.")
        return
    if not canonical_map:
        st.error("Catalogo de symbols vazio. Tente atualizar os dados.")
        return

    max_rank = max(1, total_perps)
    default_end = min(50, max_rank)

    # Sidebar
    with st.sidebar:
        st.header("Menu")
        refresh_click = st.button("Atualizar dados agora", use_container_width=True, key="sidebar_refresh")

        st.divider()
        st.header("Universo")
        rank_start, rank_end = st.slider(
            "Intervalo de ranks por volume (1 = mais negociada)",
            min_value=1,
            max_value=max_rank,
            value=(1, default_end),
            step=1,
            help="Ex.: escolha 20-60 para pular as perps mais negociadas.",
        )
        st.caption(
            f"Total de perps: {total_perps}. Ranks selecionados: {rank_start}-{min(rank_end, total_perps)}."
        )

        st.divider()
        st.header("Configuracao")
        st.caption("Ajuste universo, filtros e sizing.")
        interval = st.selectbox("Intervalo de candles", ["1h", "4h", "15m"], index=0)
        corr_min = st.slider(
            "Correlacao minima (log-ret)",
            min_value=0.0,
            max_value=1.0,
            value=0.85,
            step=0.01,
            help="Mostra apenas pares com colagem real ao ativo A.",
        )
        window = st.slider("Janela do rolling Z-score", min_value=50, max_value=500, value=200, step=25)
        entry_z = st.slider("Entrada (|Z| =)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
        exit_z = st.slider("Saida (|Z| =)", min_value=0.0, max_value=1.5, value=0.5, step=0.1)

        capital = st.number_input(
            "Capital inicial (USDT)",
            min_value=1000.0,
            max_value=1_000_000.0,
            value=10_000.0,
            step=1000.0,
        )
        risk_per_trade = st.slider(
            "Tamanho da ordem (% do capital)",
            min_value=0.05,
            max_value=1.0,
            value=0.2,
            step=0.05,
            help="Fracao do capital usada em cada posicao de pairtrade.",
        )

    if refresh_click:
        clear_caches()
        st.rerun()

    # Universo
    top_coins = ranked_universe.iloc[rank_start - 1 : rank_end]["coin"].tolist()
    if not top_coins:
        st.error("Nenhum perp no intervalo selecionado.")
        return

    st.caption(
        f"Universo atual: ranks {rank_start}-{rank_end} (1 = mais negociada) usando volume notional 24h."
    )

    st.subheader("Selecao do par")
    col_a, col_b = st.columns(2)
    with col_a:
        asset_a = st.selectbox("Ativo A (lado long do par)", top_coins, index=0)

    # Correlacoes de A com o universo
    try:
        corr_df = cached_corr_with_universe(asset_a, top_coins, interval)
    except Exception as e:
        st.error(f"Erro ao calcular correlacoes para o Ativo A: {e}")
        return

    if corr_df.empty:
        st.warning(
            "Nao foi possivel calcular correlacao com os demais perps. "
            "Tente reduzir o Top N ou mudar o intervalo."
        )
        return

    filtered_df = corr_df[corr_df["correlation"] >= corr_min]
    if filtered_df.empty:
        st.warning(
            f"Nenhum ativo B com correlacao >= {corr_min:.2f} em relacao a {asset_a}. "
            "Mostrando todos os perps para selecao."
        )
        options_b = corr_df["coin"].tolist()
    else:
        options_b = filtered_df["coin"].tolist()

    with col_b:
        asset_b = st.selectbox(
            "Ativo B (lado short do par)",
            options_b,
            index=0 if options_b else 0,
        )

    # Expander com correlacoes
    with st.expander(f"Ver correlacoes de {asset_a} com o universo selecionado"):
        st.dataframe(corr_df.style.format({"correlation": "{:.2f}"}))

    st.markdown("### Mapa rapido de correlacao (top 15)")
    top_corr = corr_df.head(15)
    if not top_corr.empty:
        corr_chart = (
            alt.Chart(top_corr)
            .mark_bar(color=PALETTE["accent"])
            .encode(
                y=alt.Y("coin:N", sort="-x", title=""),
                x=alt.X("correlation:Q", title="Correlacao (log-ret)"),
                tooltip=["coin", alt.Tooltip("correlation:Q", format=".2f")],
            )
            .properties(height=300)
        )
        st.altair_chart(corr_chart, use_container_width=True)

    # Serie de precos para o par selecionado
    try:
        series_a = cached_price_series(asset_a, interval=interval)
        series_b = cached_price_series(asset_b, interval=interval)
    except Exception as e:
        st.error(f"Erro ao carregar candles: {e}")
        return

    # Metricas + backtest do par selecionado
    try:
        metrics, ratio, zscore = compute_pair_metrics(
            series_a,
            series_b,
            window=window,
            entry_z=entry_z,
            interval=interval,
        )
    except Exception as e:
        st.error(f"Erro ao calcular metricas do par: {e}")
        return

    backtest, trades_df, equity_curve = backtest_zscore_strategy(
        ratio,
        zscore,
        entry_z=entry_z,
        exit_z=exit_z,
        capital=capital,
        risk_per_trade=risk_per_trade,
        interval=interval,
    )

    st.subheader(f"Resumo do par: {asset_a} / {asset_b}")
    st.caption("Cards de spread e risco em tempo real.")

    # Cards de metricas de spread
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Correlacao (log-ret)", f"{metrics['correlation']:.2f}")
    m2.metric("Cointegration p-value", f"{metrics['coint_pvalue']:.3f}")
    m3.metric("Beta (A vs B)", f"{metrics['beta']:.2f}")
    m4.metric("Z-score atual", f"{metrics['current_zscore']:.2f}")
    m5.metric("Vol (log-ret ratio)", f"{metrics['volatility']:.4f}")
    m6.metric(
        "Half-life (h)",
        f"{metrics['half_life_hours']:.2f}"
        if not np.isnan(metrics["half_life_hours"])
        else "N/A",
    )

    # Cards do backtest
    if backtest:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Retorno total", f"{backtest['total_return']*100:.1f}%")
        b2.metric("Max Drawdown", f"{backtest['max_drawdown']*100:.1f}%")
        b3.metric(
            "Win rate",
            f"{backtest['win_rate']*100:.1f}%"
            if not np.isnan(backtest["win_rate"])
            else "N/A",
        )
        b4.metric(
            "Retorno medio por trade",
            f"{backtest['avg_trade_return']*100:.2f}%"
            if not np.isnan(backtest["avg_trade_return"])
            else "N/A",
        )
        b5.metric(
            "Sharpe (aprox.)",
            f"{backtest['sharpe']:.2f}" if not np.isnan(backtest["sharpe"]) else "N/A",
        )

    st.markdown("### Visuais do par selecionado")
    tab_price, tab_z, tab_backtest = st.tabs(
        ["Preco x ratio", "Z-score & distribuicao", "Equity / drawdown"]
    )

    with tab_price:
        col_price, col_ratio = st.columns(2)
        with col_price:
            base_a = series_a.dropna()
            base_b = series_b.dropna()
            norm_a = series_a / base_a.iloc[0] if not base_a.empty else series_a
            norm_b = series_b / base_b.iloc[0] if not base_b.empty else series_b
            df_norm = pd.concat(
                {
                    f"{asset_a} (norm)": norm_a,
                    f"{asset_b} (norm)": norm_b,
                },
                axis=1,
            ).dropna()
            if df_norm.empty:
                st.info("Sem dados suficientes para normalizar os precos.")
            else:
                df_norm = df_norm.reset_index().rename(columns={"index": "time"})
                norm_chart = (
                    alt.Chart(df_norm)
                    .transform_fold(list(df_norm.columns[1:]), as_=["asset", "value"])
                    .mark_line(opacity=0.95, strokeWidth=2.2)
                    .encode(
                        x=alt.X("time:T", title="Tempo"),
                        y=alt.Y("value:Q", title="Preco normalizado"),
                        color=alt.Color("asset:N", title="Ativo"),
                        tooltip=["time:T", "asset:N", alt.Tooltip("value:Q", format=".3f")],
                    )
                    .properties(height=320)
                )
                st.altair_chart(norm_chart, use_container_width=True)

        with col_ratio:
            df_ratio = ratio.to_frame(name="pair_ratio").dropna().reset_index()
            if df_ratio.empty:
                st.info("Sem dados suficientes para o pair ratio.")
            else:
                ratio_chart = (
                    alt.Chart(df_ratio)
                    .mark_line(color=PALETTE["accent"], strokeWidth=2.1)
                    .encode(
                        x=alt.X("time:T", title="Tempo"),
                        y=alt.Y("pair_ratio:Q", title="Pair ratio (A / hedge B)"),
                        tooltip=["time:T", alt.Tooltip("pair_ratio:Q", format=".4f")],
                    )
                    .properties(height=320)
                )
                st.altair_chart(ratio_chart, use_container_width=True)

    with tab_z:
        df_z = zscore.to_frame(name="zscore").dropna().reset_index()
        if df_z.empty:
            st.info("Sem z-score calculado para o intervalo escolhido.")
        else:
            base_z = alt.Chart(df_z).encode(x=alt.X("time:T", title="Tempo"))
            z_line = base_z.mark_line(color=PALETTE["accent"], strokeWidth=2.2).encode(
                y=alt.Y("zscore:Q", title="Z-score")
            )
            thresholds = alt.Chart(
                pd.DataFrame(
                    {"level": [entry_z, -entry_z, exit_z, -exit_z], "type": ["Entry", "Entry", "Exit", "Exit"]}
                )
            ).mark_rule(strokeDash=[6, 4], color=PALETTE["accent_alt"]).encode(y="level:Q")
            st.altair_chart(z_line + thresholds, use_container_width=True)

            hist = (
                alt.Chart(df_z)
                .mark_bar(cornerRadius=2)
                .encode(
                    x=alt.X("zscore:Q", bin=alt.Bin(maxbins=40), title="Distribuicao de Z"),
                    y=alt.Y("count()", title="Frequencia"),
                    color=alt.value(PALETTE["accent"]),
                )
                .properties(height=240)
            )
            st.altair_chart(hist, use_container_width=True)

    with tab_backtest:
        if equity_curve is not None and not equity_curve.empty:
            eq_df = equity_curve.rename("equity").reset_index().rename(columns={"index": "time"})
            drawdown = (equity_curve / equity_curve.cummax() - 1).rename("drawdown")
            dd_df = drawdown.reset_index().rename(columns={"index": "time"})

            eq_chart = (
                alt.Chart(eq_df)
                .mark_area(opacity=0.8, color=PALETTE["accent"])
                .encode(
                    x=alt.X("time:T", title="Tempo"),
                    y=alt.Y("equity:Q", title="Equity"),
                    tooltip=["time:T", alt.Tooltip("equity:Q", format=".2f")],
                )
                .properties(height=280)
            )
            dd_chart = (
                alt.Chart(dd_df)
                .mark_area(opacity=0.7, color="#ef4444")
                .encode(
                    x=alt.X("time:T", title="Tempo"),
                    y=alt.Y("drawdown:Q", title="Drawdown"),
                    tooltip=["time:T", alt.Tooltip("drawdown:Q", format=".2%")],
                )
                .properties(height=180)
            )

            st.altair_chart(eq_chart, use_container_width=True)
            st.altair_chart(dd_chart, use_container_width=True)
        else:
            st.info("Equity curve indisponivel para o backtest atual.")

    # Trades do par selecionado + CSV
    if not trades_df.empty:
        trades_pair = trades_df.copy()
        trades_pair["asset_a"] = asset_a
        trades_pair["asset_b"] = asset_b

        st.markdown("### Trades e distribuicao do backtest")

        trade_col1, trade_col2 = st.columns(2)
        with trade_col1:
            ret_hist = (
                alt.Chart(trades_pair)
                .mark_bar(color=PALETTE["accent"])
                .encode(
                    x=alt.X("trade_return_pct:Q", bin=alt.Bin(maxbins=25), title="% retorno por trade"),
                    y=alt.Y("count()", title="Frequencia"),
                )
                .properties(height=220)
            )
            st.altair_chart(ret_hist, use_container_width=True)

        with trade_col2:
            if "holding_period_hours" in trades_pair.columns:
                hold_chart = (
                    alt.Chart(trades_pair)
                    .mark_circle(size=70, color=PALETTE["accent_alt"], opacity=0.8)
                    .encode(
                        x=alt.X("holding_period_hours:Q", title="Holding (h)"),
                        y=alt.Y("trade_return_pct:Q", title="% retorno"),
                        tooltip=[
                            "entry_time:T",
                            "exit_time:T",
                            alt.Tooltip("trade_return_pct:Q", format=".2f"),
                            alt.Tooltip("holding_period_hours:Q", format=".2f"),
                        ],
                    )
                    .properties(height=220)
                )
                st.altair_chart(hold_chart, use_container_width=True)

        with st.expander("Ver trades individuais do backtest deste par"):
            st.dataframe(
                trades_pair.sort_values("entry_time")
                .reset_index(drop=True)
                .style.format(
                    {
                        "entry_z": "{:.2f}",
                        "exit_z": "{:.2f}",
                        "entry_ratio": "{:.4f}",
                        "exit_ratio": "{:.4f}",
                        "holding_period_bars": "{:.0f}",
                        "holding_period_hours": "{:.2f}",
                        "trade_return_pct": "{:.2f}",
                    }
                )
            )

        csv_pair = trades_pair.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV com trades deste par",
            data=csv_pair,
            file_name=f"pair_trades_{asset_a}_{asset_b}_{interval}.csv",
            mime="text/csv",
        )
    else:
        st.info("Backtest nao gerou trades com os parametros atuais para este par.")

    st.markdown("---")
    st.markdown("### Scanner de pares")
    tab_signals, tab_pairs = st.tabs(["Sinais agora", "Ranking & backtest"])

    with tab_signals:
        scan_signals_button = st.button("Rodar Scan de Sinais", use_container_width=True)
        if scan_signals_button:
            signal_rows = []
            for coin in options_b:
                try:
                    series_b_scan = cached_price_series(coin, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
                    m_scan, ratio_scan, z_scan = compute_pair_metrics(
                        series_a,
                        series_b_scan,
                        window=window,
                        entry_z=entry_z,
                        interval=interval,
                    )
                    current_z = m_scan["current_zscore"]
                    if abs(current_z) >= entry_z:
                        side = "short_ratio" if current_z > 0 else "long_ratio"
                        price_a = float(series_a.dropna().iloc[-1])
                        price_b = float(series_b_scan.dropna().iloc[-1])
                        signal_rows.append(
                            {
                                "asset_a": asset_a,
                                "asset_b": coin,
                                "side": side,
                                "current_z": current_z,
                                "correlation": m_scan["correlation"],
                                "coint_pvalue": m_scan["coint_pvalue"],
                                "beta": m_scan["beta"],
                                "half_life_h": m_scan["half_life_hours"],
                                "pair_volatility": m_scan["volatility"],
                                "price_a": price_a,
                                "price_b": price_b,
                            }
                        )
                except Exception:
                    continue

            if signal_rows:
                signals_df = pd.DataFrame(signal_rows)
                signals_df["abs_z"] = signals_df["current_z"].abs()
                signals_df = signals_df.sort_values("abs_z", ascending=False)

                st.subheader("Sinais atuais (|Z| = entrada)")
                st.dataframe(
                    signals_df.drop(columns=["abs_z"]).style.format(
                        {
                            "current_z": "{:.2f}",
                            "correlation": "{:.2f}",
                            "coint_pvalue": "{:.3f}",
                            "beta": "{:.2f}",
                            "half_life_h": "{:.2f}",
                            "pair_volatility": "{:.4f}",
                            "price_a": "{:.6f}",
                            "price_b": "{:.6f}",
                        }
                    )
                )

                csv_signals = signals_df.drop(columns=["abs_z"]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download CSV com sinais atuais",
                    data=csv_signals,
                    file_name=f"pair_signals_{asset_a}_{interval}.csv",
                    mime="text/csv",
                )
            else:
                st.info("Nenhum par do universo filtrado esta em condicao de entrada (|Z| = nivel escolhido).")

    with tab_pairs:
        scan_pairs_button = st.button("Rodar Scan de Pairs", use_container_width=True)
        if scan_pairs_button:
            scan_rows = []
            all_trades = []

            for coin in options_b:
                try:
                    series_b_scan = cached_price_series(coin, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
                    m_scan, ratio_scan, z_scan = compute_pair_metrics(
                        series_a,
                        series_b_scan,
                        window=window,
                        entry_z=entry_z,
                        interval=interval,
                    )
                    bkt_scan, trades_scan, _ = backtest_zscore_strategy(
                        ratio_scan,
                        z_scan,
                        entry_z=entry_z,
                        exit_z=exit_z,
                        capital=capital,
                        risk_per_trade=risk_per_trade,
                        interval=interval,
                    )

                    if not bkt_scan:
                        continue

                    scan_rows.append(
                        {
                            "asset_a": asset_a,
                            "asset_b": coin,
                            "correlation": m_scan["correlation"],
                            "coint_pvalue": m_scan["coint_pvalue"],
                            "beta": m_scan["beta"],
                            "half_life_h": m_scan["half_life_hours"],
                            "pair_volatility": m_scan["volatility"],
                            "total_return": bkt_scan["total_return"],
                            "max_drawdown": bkt_scan["max_drawdown"],
                            "win_rate": bkt_scan["win_rate"],
                            "avg_trade_return": bkt_scan["avg_trade_return"],
                            "sharpe": bkt_scan["sharpe"],
                            "n_trades": bkt_scan["n_trades"],
                            "avg_holding_hours": bkt_scan["avg_holding_hours"],
                        }
                    )

                    if not trades_scan.empty:
                        df_tr = trades_scan.copy()
                        df_tr["asset_a"] = asset_a
                        df_tr["asset_b"] = coin
                        all_trades.append(df_tr)

                except Exception:
                    continue

            if scan_rows:
                scan_df = pd.DataFrame(scan_rows)
                scan_df = scan_df.sort_values("sharpe", ascending=False)

                st.subheader("Resultado do Scan Pairs (ranking por Sharpe)")
                st.dataframe(
                    scan_df.style.format(
                        {
                            "correlation": "{:.2f}",
                            "coint_pvalue": "{:.3f}",
                            "beta": "{:.2f}",
                            "half_life_h": "{:.2f}",
                            "pair_volatility": "{:.4f}",
                            "total_return": "{:.1%}",
                            "max_drawdown": "{:.1%}",
                            "win_rate": "{:.1%}",
                            "avg_trade_return": "{:.2%}",
                            "sharpe": "{:.2f}",
                            "avg_holding_hours": "{:.2f}",
                        }
                    )
                )

                if all_trades:
                    trades_all_df = pd.concat(all_trades, ignore_index=True)
                    csv_all = trades_all_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download CSV com trades do Scan Pairs",
                        data=csv_all,
                        file_name=f"pair_trades_scan_{asset_a}_{interval}.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Scan Pairs nao encontrou pares com dados suficientes.")

    st.markdown(
        """
        **Notas rapidas:**
        - Correlacao e volatilidade usam log returns do spread (ratio).
        - Cointegration e teste de Engle-Granger em log-precos.
        - Beta e o hedge ratio estatico `log(A) ~ log(B)`.
        - Half-life (h) e o tempo medio para o Z-score sair de |Z| = entrada e cruzar 0.
        - Scan Signals mostra apenas pares que agora estao em condicao de entrada (|Z| = nivel escolhido).
        - Scan Pairs mantem o ranking por backtest, com export dos trades em CSV.
        """
    )

    st.markdown("---")
    st.markdown("### Scanner de pares")
    tab_signals, tab_pairs = st.tabs(["Sinais agora", "Ranking & backtest"])

    # ---------- Scan de SINAIS (pares com |Z| >= entry_z agora) ----------
    with tab_signals:
        scan_signals_button = st.button("Rodar Scan de Sinais", use_container_width=True)
        if scan_signals_button:
            signal_rows = []
            for coin in options_b:
                try:
                    series_b_scan = cached_price_series(coin, interval=interval)
                    m_scan, ratio_scan, z_scan = compute_pair_metrics(
                        series_a,
                        series_b_scan,
                        window=window,
                        entry_z=entry_z,
                        interval=interval,
                    )
                    current_z = m_scan["current_zscore"]
                    if abs(current_z) >= entry_z:
                        side = "short_ratio" if current_z > 0 else "long_ratio"
                        price_a = float(series_a.dropna().iloc[-1])
                        price_b = float(series_b_scan.dropna().iloc[-1])
                        signal_rows.append(
                            {
                                "asset_a": asset_a,
                                "asset_b": coin,
                                "side": side,
                                "current_z": current_z,
                                "correlation": m_scan["correlation"],
                                "coint_pvalue": m_scan["coint_pvalue"],
                                "beta": m_scan["beta"],
                                "half_life_h": m_scan["half_life_hours"],
                                "pair_volatility": m_scan["volatility"],
                                "price_a": price_a,
                                "price_b": price_b,
                            }
                        )
                except Exception:
                    continue

            if signal_rows:
                signals_df = pd.DataFrame(signal_rows)
                # Ordena pelos maiores desvios de Z
                signals_df["abs_z"] = signals_df["current_z"].abs()
                signals_df = signals_df.sort_values("abs_z", ascending=False)

                st.subheader("Sinais atuais (|Z| = entrada)")
                st.dataframe(
                    signals_df.drop(columns=["abs_z"]).style.format(
                        {
                            "current_z": "{:.2f}",
                            "correlation": "{:.2f}",
                            "coint_pvalue": "{:.3f}",
                            "beta": "{:.2f}",
                            "half_life_h": "{:.2f}",
                            "pair_volatility": "{:.4f}",
                            "price_a": "{:.6f}",
                            "price_b": "{:.6f}",
                        }
                    )
                )

                csv_signals = signals_df.drop(columns=["abs_z"]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download CSV com sinais atuais",
                    data=csv_signals,
                    file_name=f"pair_signals_{asset_a}_{interval}.csv",
                    mime="text/csv",
                )
            else:
                st.info("Nenhum par do universo filtrado esta em condicao de entrada (|Z| = nivel escolhido).")

    # ---------- Scan de PARES (backtest ranking) ----------
    with tab_pairs:
        scan_pairs_button = st.button("Rodar Scan de Pairs", use_container_width=True)
        if scan_pairs_button:
            scan_rows = []
            all_trades = []

            for coin in options_b:
                try:
                    series_b_scan = cached_price_series(coin, interval=interval)
                    m_scan, ratio_scan, z_scan = compute_pair_metrics(
                        series_a,
                        series_b_scan,
                        window=window,
                        entry_z=entry_z,
                        interval=interval,
                    )
                    bkt_scan, trades_scan, _ = backtest_zscore_strategy(
                        ratio_scan,
                        z_scan,
                        entry_z=entry_z,
                        exit_z=exit_z,
                        capital=capital,
                        risk_per_trade=risk_per_trade,
                        interval=interval,
                    )

                    if not bkt_scan:
                        continue

                    scan_rows.append(
                        {
                            "asset_a": asset_a,
                            "asset_b": coin,
                            "correlation": m_scan["correlation"],
                            "coint_pvalue": m_scan["coint_pvalue"],
                            "beta": m_scan["beta"],
                            "half_life_h": m_scan["half_life_hours"],
                            "pair_volatility": m_scan["volatility"],
                            "total_return": bkt_scan["total_return"],
                            "max_drawdown": bkt_scan["max_drawdown"],
                            "win_rate": bkt_scan["win_rate"],
                            "avg_trade_return": bkt_scan["avg_trade_return"],
                            "sharpe": bkt_scan["sharpe"],
                            "n_trades": bkt_scan["n_trades"],
                            "avg_holding_hours": bkt_scan["avg_holding_hours"],
                        }
                    )

                    if not trades_scan.empty:
                        df_tr = trades_scan.copy()
                        df_tr["asset_a"] = asset_a
                        df_tr["asset_b"] = coin
                        all_trades.append(df_tr)

                except Exception:
                    # Se der erro em algum par, simplesmente pula
                    continue

            if scan_rows:
                scan_df = pd.DataFrame(scan_rows)
                scan_df = scan_df.sort_values("sharpe", ascending=False)

                st.subheader("Resultado do Scan Pairs (ranking por Sharpe)")
                st.dataframe(
                    scan_df.style.format(
                        {
                            "correlation": "{:.2f}",
                            "coint_pvalue": "{:.3f}",
                            "beta": "{:.2f}",
                            "half_life_h": "{:.2f}",
                            "pair_volatility": "{:.4f}",
                            "total_return": "{:.1%}",
                            "max_drawdown": "{:.1%}",
                            "win_rate": "{:.1%}",
                            "avg_trade_return": "{:.2%}",
                            "sharpe": "{:.2f}",
                            "avg_holding_hours": "{:.2f}",
                        }
                    )
                )

                if all_trades:
                    trades_all_df = pd.concat(all_trades, ignore_index=True)
                    csv_all = trades_all_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download CSV com trades do Scan Pairs",
                        data=csv_all,
                        file_name=f"pair_trades_scan_{asset_a}_{interval}.csv",
                        mime="text/csv",
                    )
            else:
                st.info("Scan Pairs nao encontrou pares com dados suficientes.")

    st.markdown(
        """
        **Notas rapidas:**
        - Correlacao e volatilidade usam log returns do spread (ratio).
        - Cointegration e teste de Engle-Granger em log-precos.
        - Beta e o hedge ratio estatico `log(A) ~ log(B)`.
        - Half-life (h) e o tempo medio para o Z-score sair de |Z| = entrada e cruzar 0.
        - Scan Signals mostra apenas pares que agora estao em condicao de entrada (|Z| = nivel escolhido).
        - Scan Pairs mantem o ranking por backtest, com export dos trades em CSV.
        """
    )


def render_pair_tab(
    top_coins: List[str],
    interval: str,
    corr_min: float,
    window: int,
    entry_z: float,
    exit_z: float,
    capital: float,
    risk_per_trade: float,
    rank_start: int,
    rank_end: int,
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
            help="Corte leve de candles usado apenas na triagem de correlacao.",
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
                    "rank_range": (rank_start, rank_end),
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
            and cache.get("rank_range") == (rank_start, rank_end)
            and cache.get("n_candles") == n_candles_corr_pair
        ):
            corr_df = cache.get("df")

    available_b = [c for c in top_coins if c != asset_a]
    if do_corr_filter:
        if corr_df is None:
            st.info("Clique em 'Calcular correlacoes' para aplicar o filtro de B.")
            options_b = available_b
        elif corr_df.empty:
            st.warning(
                "Nao foi possivel calcular correlacao com os demais perps. "
                "Tente reduzir o Top N ou mudar o intervalo."
            )
            options_b = available_b
        else:
            filtered_df = corr_df[corr_df["correlation"] >= corr_min]
            if filtered_df.empty:
                st.warning(
                    f"Nenhum ativo B com correlacao >= {corr_min:.2f} em relacao a {asset_a}. "
                    "Mostrando todos os perps para selecao."
                )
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

        st.markdown("### Mapa rapido de correlacao (top 15)")
        top_corr = corr_df.head(15)
        if not top_corr.empty:
            corr_chart = (
                alt.Chart(top_corr)
                .mark_bar(color=PALETTE["accent"])
                .encode(
                    y=alt.Y("coin:N", sort="-x", title=""),
                    x=alt.X("correlation:Q", title="Correlacao (log-ret)"),
                    tooltip=["coin", alt.Tooltip("correlation:Q", format=".2f")],
                )
                .properties(height=300)
            )
            st.altair_chart(corr_chart, use_container_width=True)
    else:
        st.caption("Correlacao do universo sera calculada apenas quando solicitado.")

    try:
        series_a = cached_price_series(asset_a, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
        series_b = cached_price_series(asset_b, interval=interval, n_candles=DEFAULT_N_CANDLES_BT)
    except Exception as e:
        st.error(f"Erro ao carregar candles: {e}")
        return

    try:
        metrics, ratio, zscore = compute_pair_metrics(
            series_a,
            series_b,
            window=window,
            entry_z=entry_z,
            interval=interval,
        )
    except Exception as e:
        st.error(f"Erro ao calcular metricas do par: {e}")
        return

    backtest, trades_df, equity_curve = backtest_zscore_strategy(
        ratio,
        zscore,
        entry_z=entry_z,
        exit_z=exit_z,
        capital=capital,
        risk_per_trade=risk_per_trade,
        interval=interval,
    )

    st.subheader(f"Resumo do par: {asset_a} / {asset_b}")
    st.caption("Cards de spread e risco em tempo real.")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Correlacao (log-ret)", f"{metrics['correlation']:.2f}")
    m2.metric(
        "Cointegration p-value",
        f"{metrics['coint_pvalue']:.3f}" if not np.isnan(metrics["coint_pvalue"]) else "N/A",
    )
    m3.metric("Beta (A vs B)", f"{metrics['beta']:.2f}")
    m4.metric("Z-score atual", f"{metrics['current_zscore']:.2f}")
    m5.metric("Vol (log-ret ratio)", f"{metrics['volatility']:.4f}")
    m6.metric(
        "Half-life (h)",
        f"{metrics['half_life_hours']:.2f}"
        if not np.isnan(metrics["half_life_hours"])
        else "N/A",
    )

    if backtest:
        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("Retorno total", f"{backtest['total_return']*100:.1f}%")
        b2.metric("Max Drawdown", f"{backtest['max_drawdown']*100:.1f}%")
        b3.metric(
            "Win rate",
            f"{backtest['win_rate']*100:.1f}%"
            if not np.isnan(backtest["win_rate"])
            else "N/A",
        )
        b4.metric(
            "Retorno medio por trade",
            f"{backtest['avg_trade_return']*100:.2f}%"
            if not np.isnan(backtest["avg_trade_return"])
            else "N/A",
        )
        b5.metric(
            "Sharpe (aprox.)",
            f"{backtest['sharpe']:.2f}" if not np.isnan(backtest["sharpe"]) else "N/A",
        )

    st.markdown("### Visuais do par selecionado")
    tab_price, tab_z, tab_backtest = st.tabs(
        ["Preco x ratio", "Z-score & distribuicao", "Equity / drawdown"]
    )

    with tab_price:
        col_price, col_ratio = st.columns(2)
        with col_price:
            base_a = series_a.dropna()
            base_b = series_b.dropna()
            norm_a = series_a / base_a.iloc[0] if not base_a.empty else series_a
            norm_b = series_b / base_b.iloc[0] if not base_b.empty else series_b
            df_norm = pd.concat(
                {
                    f"{asset_a} (norm)": norm_a,
                    f"{asset_b} (norm)": norm_b,
                },
                axis=1,
            ).dropna()
            if df_norm.empty:
                st.info("Sem dados suficientes para normalizar os precos.")
            else:
                df_norm = df_norm.reset_index().rename(columns={"index": "time"})
                norm_chart = (
                    alt.Chart(df_norm)
                    .transform_fold(list(df_norm.columns[1:]), as_=["asset", "value"])
                    .mark_line(opacity=0.95, strokeWidth=2.2)
                    .encode(
                        x=alt.X("time:T", title="Tempo"),
                        y=alt.Y("value:Q", title="Preco normalizado"),
                        color=alt.Color("asset:N", title="Ativo"),
                        tooltip=["time:T", "asset:N", alt.Tooltip("value:Q", format=".3f")],
                    )
                    .properties(height=320)
                )
                st.altair_chart(norm_chart.interactive(), use_container_width=True)

        with col_ratio:
            df_ratio = ratio.to_frame(name="pair_ratio").dropna().reset_index()
            if df_ratio.empty:
                st.info("Sem dados suficientes para o pair ratio.")
            else:
                ratio_chart = (
                    alt.Chart(df_ratio)
                    .mark_line(color=PALETTE["accent"], strokeWidth=2.1)
                    .encode(
                        x=alt.X("time:T", title="Tempo"),
                        y=alt.Y("pair_ratio:Q", title="Pair ratio (A / hedge B)"),
                        tooltip=["time:T", alt.Tooltip("pair_ratio:Q", format=".4f")],
                    )
                    .properties(height=320)
                )
                st.altair_chart(ratio_chart.interactive(), use_container_width=True)

    with tab_z:
        df_z = zscore.to_frame(name="zscore").dropna().reset_index()
        if df_z.empty:
            st.info("Sem z-score calculado para o intervalo escolhido.")
        else:
            base_z = alt.Chart(df_z).encode(x=alt.X("time:T", title="Tempo"))
            z_line = base_z.mark_line(color=PALETTE["accent"], strokeWidth=2.2).encode(
                y=alt.Y("zscore:Q", title="Z-score")
            )
            thresholds = alt.Chart(
                pd.DataFrame(
                    {
                        "level": [entry_z, -entry_z, exit_z, -exit_z],
                        "type": ["Entry", "Entry", "Exit", "Exit"],
                    }
                )
            ).mark_rule(strokeDash=[6, 4], color=PALETTE["accent_alt"]).encode(y="level:Q")
            st.altair_chart((z_line + thresholds).interactive(), use_container_width=True)

            hist = (
                alt.Chart(df_z)
                .mark_bar(cornerRadius=2)
                .encode(
                    x=alt.X("zscore:Q", bin=alt.Bin(maxbins=40), title="Distribuicao de Z"),
                    y=alt.Y("count()", title="Frequencia"),
                    color=alt.value(PALETTE["accent"]),
                )
                .properties(height=240)
            )
            st.altair_chart(hist, use_container_width=True)

    with tab_backtest:
        if equity_curve is not None and not equity_curve.empty:
            eq_df = equity_curve.rename("equity").reset_index().rename(columns={"index": "time"})
            drawdown = (equity_curve / equity_curve.cummax() - 1).rename("drawdown")
            dd_df = drawdown.reset_index().rename(columns={"index": "time"})

            eq_chart = (
                alt.Chart(eq_df)
                .mark_area(opacity=0.8, color=PALETTE["accent"])
                .encode(
                    x=alt.X("time:T", title="Tempo"),
                    y=alt.Y("equity:Q", title="Equity"),
                    tooltip=["time:T", alt.Tooltip("equity:Q", format=".2f")],
                )
                .properties(height=280)
            )
            dd_chart = (
                alt.Chart(dd_df)
                .mark_area(opacity=0.7, color="#ef4444")
                .encode(
                    x=alt.X("time:T", title="Tempo"),
                    y=alt.Y("drawdown:Q", title="Drawdown"),
                    tooltip=["time:T", alt.Tooltip("drawdown:Q", format=".2%")],
                )
                .properties(height=180)
            )

            st.altair_chart(eq_chart.interactive(), use_container_width=True)
            st.altair_chart(dd_chart.interactive(), use_container_width=True)
        else:
            st.info("Equity curve indisponivel para o backtest atual.")

    if not trades_df.empty:
        trades_pair = trades_df.copy()
        trades_pair["asset_a"] = asset_a
        trades_pair["asset_b"] = asset_b

        st.markdown("### Trades e distribuicao do backtest")

        trade_col1, trade_col2 = st.columns(2)
        with trade_col1:
            ret_hist = (
                alt.Chart(trades_pair)
                .mark_bar(color=PALETTE["accent"])
                .encode(
                    x=alt.X("trade_return_pct:Q", bin=alt.Bin(maxbins=25), title="% retorno por trade"),
                    y=alt.Y("count()", title="Frequencia"),
                )
                .properties(height=220)
            )
            st.altair_chart(ret_hist, use_container_width=True)

        with trade_col2:
            if "holding_period_hours" in trades_pair.columns:
                hold_chart = (
                    alt.Chart(trades_pair)
                    .mark_circle(size=70, color=PALETTE["accent_alt"], opacity=0.8)
                    .encode(
                        x=alt.X("holding_period_hours:Q", title="Holding (h)"),
                        y=alt.Y("trade_return_pct:Q", title="% retorno"),
                        tooltip=[
                            "entry_time:T",
                            "exit_time:T",
                            alt.Tooltip("trade_return_pct:Q", format=".2f"),
                            alt.Tooltip("holding_period_hours:Q", format=".2f"),
                        ],
                    )
                    .properties(height=220)
                )
                st.altair_chart(hold_chart, use_container_width=True)

        with st.expander("Ver trades individuais do backtest deste par"):
            st.dataframe(
                trades_pair.sort_values("entry_time")
                .reset_index(drop=True)
                .style.format(
                    {
                        "entry_z": "{:.2f}",
                        "exit_z": "{:.2f}",
                        "entry_ratio": "{:.4f}",
                        "exit_ratio": "{:.4f}",
                        "holding_period_bars": "{:.0f}",
                        "holding_period_hours": "{:.2f}",
                        "trade_return_pct": "{:.2f}",
                    }
                )
            )

        csv_pair = trades_pair.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV com trades deste par",
            data=csv_pair,
            file_name=f"pair_trades_{asset_a}_{asset_b}_{interval}.csv",
            mime="text/csv",
        )
    else:
        st.info("Backtest nao gerou trades com os parametros atuais para este par.")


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
    st.caption("Triagem barata por correlacao + backtest completo apenas nos candidatos.")

    st.markdown("#### Estagio 1 — triagem")
    tri_col1, tri_col2, tri_col3, tri_col4, tri_col5 = st.columns(5)
    n_candles_corr_uni = tri_col1.number_input(
        "n_candles_corr",
        min_value=100,
        max_value=10000,
        value=DEFAULT_N_CANDLES_CORR,
        step=100,
        help="Quantidade de candles curta para montar a matriz de correlacao.",
        key="uni_corr_candles",
    )
    corr_min_stage1 = tri_col2.slider(
        "Corr minima (triagem)",
        min_value=0.0,
        max_value=1.0,
        value=float(corr_min),
        step=0.01,
        help="Aplica limiar de correlacao nos candidatos.",
        key="uni_corr_min",
    )
    top_k_per_asset = tri_col3.number_input(
        "Top K por ativo",
        min_value=0,
        max_value=50,
        value=3,
        step=1,
        help="0 desliga este filtro.",
        key="uni_top_k",
    )
    max_pairs = tri_col4.number_input(
        "Cap max de pares",
        min_value=1,
        max_value=2000,
        value=120,
        step=10,
        help="Limite final de pares candidatos enviados ao backtest.",
        key="uni_max_pairs",
    )
    max_workers_uni = tri_col5.number_input(
        "Workers",
        min_value=1,
        max_value=16,
        value=4,
        step=1,
        help="Reduza se tiver erros 429 (Too Many Requests).",
        key="uni_workers",
    )

    st.markdown("#### Estagio 2 — backtest")
    bt_col1, bt_col2, bt_col3 = st.columns(3)
    n_candles_bt_uni = bt_col1.number_input(
        "n_candles_bt",
        min_value=500,
        max_value=20000,
        value=DEFAULT_N_CANDLES_BT,
        step=500,
        help="Corte de candles usado para o backtest completo.",
        key="uni_bt_candles",
    )
    do_coint_uni = bt_col2.checkbox(
        "Calcular cointegration (Engle-Granger)",
        value=True,
        help="Desmarque para pular o teste de coint e ganhar velocidade.",
        key="uni_do_coint",
    )
    use_score = bt_col3.checkbox(
        "Calcular score composto",
        value=False,
        help="Score normalizado usando pesos ajustaveis.",
        key="uni_score_toggle",
    )

    score_weights = {}
    if use_score:
        sw1, sw2, sw3, sw4, sw5, sw6 = st.columns(6)
        score_weights["win_rate"] = sw1.number_input("Peso win_rate", value=1.0, step=0.1, key="w_win")
        score_weights["sharpe"] = sw2.number_input("Peso sharpe", value=1.0, step=0.1, key="w_sharpe")
        score_weights["max_dd"] = sw3.number_input("Peso max_dd (-)", value=-0.5, step=0.1, key="w_dd")
        score_weights["hold"] = sw4.number_input("Peso holding (-)", value=-0.25, step=0.05, key="w_hold")
        score_weights["corr"] = sw5.number_input("Peso correlation", value=0.5, step=0.1, key="w_corr")
        score_weights["pvalue"] = sw6.number_input("Peso pvalue bonus", value=0.25, step=0.05, key="w_pv")

    run_universe = st.button("Rodar ranking do universo", use_container_width=True, key="run_uni")

    if run_universe:
        with st.spinner("Estagio 1: baixando precos e calculando matriz de correlacao..."):
            returns_map, errors_stage1 = load_universe_returns(
                top_coins,
                interval=interval,
                n_candles=n_candles_corr_uni,
                max_workers=max_workers_uni,
            )

        if errors_stage1:
            st.warning(
                "Alguns ativos falharam na triagem e foram ignorados:\n"
                + "\n".join(f"- {err}" for err in errors_stage1)
            )

        if not returns_map:
            st.error("Nenhum ativo com dados suficientes para montar a matriz de correlacao.")
            return

        top_k_value = int(top_k_per_asset) if top_k_per_asset and top_k_per_asset > 0 else None
        candidates = generate_candidate_pairs(
            returns_map,
            corr_min=corr_min_stage1,
            top_k_per_asset=top_k_value,
            max_pairs=int(max_pairs) if max_pairs else None,
        )

        st.info(
            f"Triagem pronta: {len(candidates)} pares candidatos a partir de {len(returns_map)} ativos. "
            f"Limiar corr >= {corr_min_stage1:.2f}, top_k={top_k_value or 'off'}, cap={max_pairs}."
        )

        if not candidates:
            st.warning("Nenhum par candidato passou nos filtros da triagem.")
            return

        with st.spinner("Estagio 2: rodando backtests completos nos candidatos..."):
            uni_results, errors_stage2 = run_backtest_on_candidates(
                candidates,
                interval=interval,
                n_candles_bt=n_candles_bt_uni,
                window=window,
                entry_z=entry_z,
                exit_z=exit_z,
                capital=capital,
                risk_per_trade=risk_per_trade,
                do_coint=do_coint_uni,
            )

        if errors_stage2:
            st.warning("Alguns pares foram pulados no backtest:\n" + "\n".join(f"- {err}" for err in errors_stage2))

        if not uni_results:
            st.info("Nenhum resultado de backtest foi gerado para os candidatos.")
            return

        result_df = pd.DataFrame(uni_results)

        if use_score:
            result_df = add_composite_score(
                result_df,
                win_rate_w=score_weights["win_rate"],
                sharpe_w=score_weights["sharpe"],
                max_dd_w=score_weights["max_dd"],
                hold_w=score_weights["hold"],
                corr_w=score_weights["corr"],
                pvalue_w=score_weights["pvalue"],
            )

        sort_column = st.selectbox(
            "Coluna principal para ordenacao",
            options=list(result_df.columns),
            index=list(result_df.columns).index("score") if use_score and "score" in result_df.columns else 0,
            key="uni_sort_col",
        )
        ascending = st.checkbox("Ordenar em ordem crescente", value=False, key="uni_sort_dir")
        result_df = result_df.sort_values(sort_column, ascending=ascending)

        st.markdown("### Resultado final do ranking")
        st.dataframe(
            result_df.style.format(
                {
                    "correlation": "{:.2f}",
                    "corr_stage1": "{:.2f}",
                    "coint_pvalue": "{:.3f}",
                    "beta": "{:.2f}",
                    "half_life_h": "{:.2f}",
                    "total_return": "{:.1%}",
                    "max_drawdown": "{:.1%}",
                    "win_rate": "{:.1%}",
                    "avg_trade_return": "{:.2%}",
                    "sharpe": "{:.2f}",
                    "avg_holding_hours": "{:.2f}",
                    "score": "{:.3f}",
                }
            )
        )

        csv_uni = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV do ranking",
            data=csv_uni,
            file_name=f"universe_ranking_{interval}.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_signals_tab(
    top_coins: List[str],
    interval: str,
    window: int,
    entry_z: float,
    canonical_map: Dict[str, str],
) -> None:
    col_head, col_ref = st.columns([0.8, 0.2])
    with col_head:
        st.subheader("Sinais Ativos")
        st.caption("Gerencie pares favoritos e cheque sinais rapidamente.")
    with col_ref:
        auto_refresh = st.checkbox("Auto-refresh", value=False, key="sig_autorefresh")
        if auto_refresh and st_autorefresh:
            st_autorefresh(interval=60000, key="sig_refresher")

    favs = load_favorites_state(canonical_map)
    use_log = DEFAULT_USE_LOG
    ddof = DEFAULT_ROLLING_DDOF

    with st.expander("➕ Adicionar pares em lote", expanded=False):
        new_pairs_text = st.text_area(
            "Insira pares (um por linha). Formatos aceitos: BTC/ETH, BTC,ETH ou BTC ETH.",
            key="fav_input_area",
            height=120,
        )
        if st.button("Adicionar/Atualizar lista", use_container_width=True, key="fav_add_btn"):
            lines = [l for l in new_pairs_text.splitlines() if l.strip()]
            parsed: List[Dict] = []
            invalid: List[str] = []
            missing: List[str] = []
            for line in lines:
                norm = normalize_pair_str(line)
                if not norm:
                    invalid.append(line)
                    continue
                raw_a, raw_b = norm
                a, b = canonicalize_pair_tokens(raw_a, raw_b, canonical_map)
                if not a or not b:
                    missing.append(f"{raw_a}/{raw_b}")
                    continue
                parsed.append({"a": a, "b": b, "enabled": True, "tag": "", "notes": ""})

            if invalid:
                st.warning("Nao foi possivel interpretar algumas linhas:\n- " + "\n- ".join(invalid))
            if missing:
                st.warning("Alguns tickers nao existem no catalogo e foram ignorados:\n- " + "\n- ".join(missing))

            if parsed:
                favs.extend(parsed)
                save_favorites_state(favs, canonical_map)
                st.toast(f"{len(parsed)} pares adicionados/atualizados.", icon="✅")
                st.rerun()

    st.markdown("#### Favoritos")
    df_fav = favorites_to_df(favs)
    edited_df = st.data_editor(
        df_fav,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "a": st.column_config.TextColumn("Ativo A"),
            "b": st.column_config.TextColumn("Ativo B"),
            "enabled": st.column_config.CheckboxColumn("Habilitado"),
            "tag": st.column_config.TextColumn("Tag"),
            "notes": st.column_config.TextColumn("Notas"),
        },
        key="fav_editor",
    )
    if st.button("Salvar alterações", use_container_width=True, key="fav_save_btn"):
        save_favorites_state(edited_df.to_dict(orient="records"), canonical_map)
        st.toast("Favoritos salvos.", icon="💾")

    col_exp, col_imp = st.columns(2)
    with col_exp:
        fav_json = json.dumps(load_favorites_state(canonical_map), ensure_ascii=False, indent=2)
        st.download_button(
            "Exportar favoritos (JSON)",
            data=fav_json,
            file_name="favoritos_pares.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_imp:
        uploaded = st.file_uploader("Importar favoritos (JSON)", type=["json"], key="fav_import")
        merge_mode = st.radio("Modo de importacao", ["Mesclar", "Substituir"], horizontal=True, key="fav_merge_mode")
        if uploaded is not None:
            try:
                data = json.load(uploaded)
                if not isinstance(data, list):
                    raise ValueError("JSON deve ser uma lista.")
                incoming = dedup_favorites(data)
                if merge_mode == "Mesclar":
                    favs = dedup_favorites(load_favorites_state(canonical_map) + incoming)
                else:
                    favs = incoming
                save_favorites_state(favs, canonical_map)
                st.toast(f"Importados {len(incoming)} pares.", icon="📥")
                st.rerun()
            except Exception as exc:
                st.error(f"Erro ao importar JSON: {exc}")

    st.markdown("#### Scanner de sinais")
    show_only_entries = st.checkbox("Mostrar apenas sinais de entrada (|z| >= entry_z)", value=True, key="fav_filter")
    scan_btn = st.button("Checar sinais agora", use_container_width=True, key="fav_scan_btn")

    if scan_btn:
        enabled = [f for f in load_favorites_state(canonical_map) if f.get("enabled", True)]
        if not enabled:
            st.info("Nenhum favorito habilitado para escanear.")
            return
        n_candles_scan = DEFAULT_N_CANDLES_BT
        with st.spinner("Buscando candles e calculando sinais..."):
            df_signals, failures = scan_favorite_signals(
                enabled,
                interval=interval,
                window=window,
                entry_z=entry_z,
                canonical_map=canonical_map,
                use_log=use_log,
                ddof=ddof,
                n_candles=n_candles_scan,
            )
        if failures:
            fail_df = pd.DataFrame(failures)
            if not fail_df.empty:
                st.markdown("#### Falhas no scan")
                st.dataframe(fail_df, use_container_width=True)

        if df_signals.empty:
            st.session_state["last_signals_df"] = pd.DataFrame()
            st.session_state["signals_df"] = pd.DataFrame()
            st.session_state["signal_ctx"] = {}
            st.info("Sem dados suficientes para gerar sinais.")
            return

        st.session_state["signals_df"] = df_signals.copy()
        st.session_state["signal_ctx"] = build_signal_ctx(
            df_signals,
            interval=interval,
            window=window,
            n_candles=n_candles_scan,
            use_log=use_log,
            ddof=ddof,
        )

        df_display = df_signals
        if show_only_entries:
            df_display = df_display[df_display["abs_z"] >= entry_z]

        if df_display.empty:
            st.session_state["last_signals_df"] = pd.DataFrame()
            st.info("Nenhum par em condicao de entrada segundo entry_z atual.")
            return

        st.session_state["last_signals_df"] = df_display.copy()

        fmt_cols = {
            "z": "{:.2f}",
            "abs_z": "{:.2f}",
            "beta": "{:.2f}",
            "corr": "{:.2f}",
            "half_life_h": "{:.2f}",
        }
        st.dataframe(
            df_display.drop(columns=["last_candle_ts"], errors="ignore").style.format(fmt_cols),
            use_container_width=True,
        )

        # --- Quick Execution Section ---
        st.divider()
        st.markdown("### ⚡ Execução & Análise Rápida")
        
        sigs = st.session_state["last_signals_df"]
        if not sigs.empty:
            s_col1, s_col2 = st.columns([1, 2])
            with s_col1:
                selected_sig_pair = st.selectbox("Selecione o par para analisar:", sigs["pair"].unique(), key="quick_sel_pair")
                sig_row = sigs[sigs["pair"] == selected_sig_pair].iloc[0]
                
                st.info(
                    f"**Sinal:** {sig_row.get('signal', 'N/A')}\n\n"
                    f"**Z-Score:** {sig_row['z']:.2f}\n\n"
                    f"**Half-Life:** {sig_row['half_life_h']:.1f} h"
                )
                
                if st.button("🚀 Abrir Posição Agora", use_container_width=True, key="quick_add_pos"):
                    current_positions = load_positions_state(canonical_map)
                    exists = any(
                        p.get("a", "").lower() == str(sig_row["A"]).lower() and 
                        p.get("b", "").lower() == str(sig_row["B"]).lower()
                        for p in current_positions
                    )
                    if exists:
                        st.warning("Esta posição já está aberta.")
                    else:
                        direction_map = {
                            "SHORT A / LONG B": "SHORT_A_LONG_B",
                            "LONG A / SHORT B": "LONG_A_SHORT_B",
                        }
                        direction = direction_map.get(sig_row.get("signal", ""), "SHORT_A_LONG_B")
                        new_pos = {
                            "id": str(uuid4()),
                            "a": sig_row["A"],
                            "b": sig_row["B"],
                            "direction": direction,
                            "opened_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                            "entry_z": float(sig_row["z"]),
                            "notes": "Via Quick Trade",
                            "enabled": True,
                        }
                        current_positions.append(new_pos)
                        save_positions_state(current_positions, canonical_map)
                        st.toast(f"Posição {selected_sig_pair} aberta com sucesso!", icon="🚀")
            
            with s_col2:
                with st.spinner(f"Carregando gráfico de {selected_sig_pair}..."):
                    try:
                        sa = cached_price_series(sig_row["A"], interval=interval)
                        sb = cached_price_series(sig_row["B"], interval=interval)
                        # Recalculate Z for visual
                        _, _, z_series = compute_pair_metrics(
                            sa, sb, window=window, entry_z=entry_z, interval=interval
                        )
                        z_df = z_series.to_frame(name="zscore").dropna().reset_index()
                        
                        base_z = alt.Chart(z_df).mark_line(color=PALETTE["accent"]).encode(
                            x=alt.X("time:T", title=None),
                            y=alt.Y("zscore:Q", title="Z-Score"),
                            tooltip=["time:T", alt.Tooltip("zscore:Q", format=".2f")]
                        ).properties(height=250, title=f"Z-Score Recente: {selected_sig_pair}")
                        
                        st.altair_chart(base_z.interactive(), use_container_width=True)
                    except Exception as e:
                        st.error(f"Não foi possível carregar o gráfico: {e}")


def render_positions_tab(
    interval: str,
    window: int,
    entry_z: float,
    exit_z: float,
    canonical_map: Dict[str, str],
) -> None:
    st.subheader("Posições Ativas")
    st.caption("Monitor de trade em andamento com atualizacao automatica.")

    positions = load_positions_state(canonical_map)

    if st_autorefresh is not None and positions:
        st_autorefresh(interval=60_000, key="positions_autorefresh")
    elif st_autorefresh is None:
        st.caption("Auto-refresh indisponivel. Instale streamlit-autorefresh.")

    if st.button("Atualizar agora", use_container_width=True, key="positions_refresh_btn"):
        st.rerun()

    st.markdown("#### Gerenciar posicoes abertas")
    df_positions = positions_to_df(positions)
    edited_df = st.data_editor(
        df_positions,
        use_container_width=True,
        num_rows="fixed",
        column_config={
            "id": st.column_config.TextColumn("ID"),
            "a": st.column_config.TextColumn("Ativo A"),
            "b": st.column_config.TextColumn("Ativo B"),
            "direction": st.column_config.SelectboxColumn("Direcao", options=DIRECTIONS),
            "opened_at": st.column_config.TextColumn("Abertura"),
            "entry_z": st.column_config.NumberColumn("Entry Z", format="%.2f"),
            "notes": st.column_config.TextColumn("Notas"),
            "enabled": st.column_config.CheckboxColumn("Ativa"),
        },
        disabled=["id", "opened_at"],
        key="positions_editor",
    )
    if st.button("Salvar posicoes", use_container_width=True, key="positions_save_btn"):
        updated = edited_df.to_dict(orient="records")
        normalized, unknown = save_positions_state(updated, canonical_map)
        if unknown:
            st.error("Ativos desconhecidos: " + ", ".join(sorted(set(unknown))))
            return
        st.toast("Posições salvas.", icon="💾")
        st.rerun()

    if positions:
        close_labels = {}
        for pos in positions:
            pos_id = str(pos.get("id", ""))
            short_id = pos_id[:6] if pos_id else "n/a"
            label = f"{pos.get('a')}/{pos.get('b')} ({pos.get('direction')}) [{short_id}]"
            close_labels[label] = pos_id
        close_choice = st.selectbox(
            "Selecionar posicao para fechar",
            options=list(close_labels.keys()),
            key="positions_close_select",
        )
        if st.button("Marcar como fechada", use_container_width=True, key="positions_close_btn"):
            pos_id = close_labels.get(close_choice)
            if pos_id:
                closed = close_position(pos_id, DEFAULT_ACTIVE_PATH, DEFAULT_CLOSED_PATH)
                if closed:
                    st.session_state["active_positions"] = [p for p in positions if p.get("id") != pos_id]
                    st.toast("Posição fechada e arquivada.", icon="✅")
                    st.rerun()
    else:
        st.info("Nenhuma posicao aberta ainda.")

    st.markdown("#### Abrir nova posicao")
    col_manual, col_import = st.columns(2)
    with col_manual:
        with st.form("pos_add_form"):
            st.markdown("**Adicionar manualmente**")
            col_a, col_b, col_dir = st.columns(3)
            raw_a = col_a.text_input("Ativo A", key="pos_add_a")
            raw_b = col_b.text_input("Ativo B", key="pos_add_b")
            direction = col_dir.selectbox("Direcao", options=DIRECTIONS, key="pos_add_dir")
            notes = st.text_input("Notas", key="pos_add_notes")
            st.caption(f"entry_z atual: {entry_z:.2f}")
            submitted = st.form_submit_button("Adicionar posicao")
        if submitted:
            a, b = canonicalize_pair_tokens(raw_a, raw_b, canonical_map)
            if not a or not b:
                st.error("Ativo A/B desconhecido no catalogo.")
            else:
                exists = any(
                    p.get("a", "").lower() == a.lower() and p.get("b", "").lower() == b.lower()
                    for p in positions
                )
                if exists:
                    st.warning("Essa posicao ja esta na lista.")
                else:
                    new_position = {
                        "id": str(uuid4()),
                        "a": a,
                        "b": b,
                        "direction": direction,
                        "opened_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                        "entry_z": float(entry_z),
                        "notes": notes or "",
                        "enabled": True,
                    }
                    positions.append(new_position)
                    normalized, unknown = save_positions_state(positions, canonical_map)
                    if unknown:
                        st.error("Ativos desconhecidos: " + ", ".join(sorted(set(unknown))))
                    else:
                        st.toast("Posição adicionada manualmente.", icon="🚀")
                        st.rerun()
    with col_import:
        st.markdown("**Importar da aba Sinais Ativos**")
        last_signals = st.session_state.get("last_signals_df")
        if last_signals is None or last_signals.empty:
            st.info("Rode o scanner na aba Sinais Ativos para importar.")
        else:
            options = last_signals["pair"].tolist()
            selected_pair = st.selectbox(
                "Selecionar par dos sinais",
                options=options,
                key="pos_import_select",
            )
            row = last_signals[last_signals["pair"] == selected_pair].iloc[0]
            signal = row.get("signal", "")
            direction_map = {
                "SHORT A / LONG B": "SHORT_A_LONG_B",
                "LONG A / SHORT B": "LONG_A_SHORT_B",
            }
            imported_direction = direction_map.get(signal)
            if imported_direction:
                st.caption(f"Direcao sugerida: {imported_direction}")
            if st.button("Abrir posicao", use_container_width=True, key="pos_import_btn"):
                if not imported_direction:
                    st.error("Sinal atual nao indica entrada.")
                else:
                    a = str(row.get("A", "")).strip()
                    b = str(row.get("B", "")).strip()
                    exists = any(
                        p.get("a", "").lower() == a.lower() and p.get("b", "").lower() == b.lower()
                        for p in positions
                    )
                    if exists:
                        st.warning("Essa posicao ja esta na lista.")
                    else:
                        new_position = {
                            "id": str(uuid4()),
                            "a": a,
                            "b": b,
                            "direction": imported_direction,
                            "opened_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                            "entry_z": float(entry_z),
                            "notes": f"Importado de Sinais Ativos - {signal}",
                            "enabled": True,
                        }
                        positions.append(new_position)
                        normalized, unknown = save_positions_state(positions, canonical_map)
                        if unknown:
                            st.error("Ativos desconhecidos: " + ", ".join(sorted(set(unknown))))
                        else:
                            st.toast("Posição importada e adicionada.", icon="🚀")
                            st.rerun()

    st.markdown("#### Monitoramento")
    monitor_positions = [p for p in positions if p.get("enabled", True)]
    if not monitor_positions:
        st.info("Nenhuma posicao habilitada para monitorar.")
        return

    labels = {}
    for pos in monitor_positions:
        pos_id = str(pos.get("id", ""))
        short_id = pos_id[:6] if pos_id else "n/a"
        label = f"{pos.get('a')}/{pos.get('b')} ({pos.get('direction')}) [{short_id}]"
        labels[label] = pos_id
    selected_label = st.selectbox(
        "Selecionar posicao para monitorar",
        options=list(labels.keys()),
        key="positions_monitor_select",
    )
    selected_id = labels.get(selected_label)
    current_pos = next((p for p in monitor_positions if p.get("id") == selected_id), None)
    if current_pos is None:
        st.info("Posicao selecionada nao encontrada.")
        return

    pair_key = f"{current_pos.get('a')}/{current_pos.get('b')}"
    signal_ctx = st.session_state.get("signal_ctx", {})
    signals_df = st.session_state.get("signals_df")
    ctx = signal_ctx.get(pair_key)

    if ctx:
        monitor_interval = str(ctx.get("interval", interval))
        monitor_window = int(ctx.get("window", window))
        monitor_n_candles = int(ctx.get("n_candles", DEFAULT_N_CANDLES_BT))
        monitor_use_log = bool(ctx.get("use_log", DEFAULT_USE_LOG))
        monitor_ddof = int(ctx.get("ddof", DEFAULT_ROLLING_DDOF))
        monitor_beta = ctx.get("beta")
        monitor_corr = ctx.get("corr")
        monitor_half_life = ctx.get("half_life_h")
        scanner_last_ts = ensure_utc(ctx.get("last_candle_ts"))
    else:
        monitor_interval = interval
        monitor_window = window
        monitor_n_candles = DEFAULT_N_CANDLES_BT
        monitor_use_log = DEFAULT_USE_LOG
        monitor_ddof = DEFAULT_ROLLING_DDOF
        monitor_beta = None
        monitor_corr = None
        monitor_half_life = None
        scanner_last_ts = None
        st.caption("Contexto do scanner nao encontrado; usando configuracao atual para este par.")

    st.caption("Modo: Exato (candle fechado).")

    n_points_default = max(100, min(2000, int(monitor_window)))
    n_points = st.number_input(
        "Ultimos N pontos do Z",
        min_value=100,
        max_value=2000,
        value=n_points_default,
        step=50,
        key="positions_n_points",
    )

    try:
        series_a = cached_price_series_fast(
            current_pos["a"], interval=monitor_interval, n_candles=monitor_n_candles
        )
        series_b = cached_price_series_fast(
            current_pos["b"], interval=monitor_interval, n_candles=monitor_n_candles
        )
        series_a = series_a.copy()
        series_b = series_b.copy()
        series_a.index = ensure_utc_index(series_a.index)
        series_b.index = ensure_utc_index(series_b.index)
        if scanner_last_ts is not None and not pd.isna(scanner_last_ts):
            scanner_last_ts = ensure_utc(scanner_last_ts)
            series_a = series_a[series_a.index <= scanner_last_ts]
            series_b = series_b[series_b.index <= scanner_last_ts]

        if monitor_beta is not None and not pd.isna(monitor_beta):
            zscore = compute_z_series(
                series_a,
                series_b,
                window=monitor_window,
                beta=float(monitor_beta),
                use_log=monitor_use_log,
                ddof=monitor_ddof,
            )
        else:
            cfg = {
                "window": monitor_window,
                "entry_z": entry_z,
                "interval": monitor_interval,
                "use_log": monitor_use_log,
                "ddof": monitor_ddof,
            }
            metrics, _ratio, zscore = compute_pair_metrics(
                series_a,
                series_b,
                cfg=cfg,
                do_coint=False,
            )
            monitor_beta = metrics.get("beta")
            monitor_corr = metrics.get("correlation")
            monitor_half_life = metrics.get("half_life_hours")
    except Exception as exc:
        st.error(f"Erro ao calcular metricas do par: {exc}")
        return

    zscore = zscore.dropna()
    if zscore.empty:
        st.info("Serie de Z-score vazia para este par.")
        return

    current_z = float(zscore.iloc[-1])
    abs_z = abs(current_z)
    exit_now = abs_z <= exit_z
    exit_condition = f"Sair quando |z| <= {exit_z:.2f}"

    def fmt_value(value: float, fmt: str = "{:.2f}") -> str:
        if value is None or pd.isna(value):
            return "-"
        return fmt.format(value)

    def fmt_ts(value) -> str:
        if value is None or pd.isna(value):
            return "-"
        ts = ensure_utc(value)
        return ts.strftime("%Y-%m-%d %H:%M:%S")

    last_update = ensure_utc(zscore.dropna().index.max())
    if last_update is None or pd.isna(last_update):
        last_update_str = "-"
    else:
        last_update_str = last_update.strftime("%Y-%m-%d %H:%M")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("z_atual", fmt_value(current_z))
    m2.metric("|z|", fmt_value(abs_z))
    m3.metric("beta", fmt_value(monitor_beta))
    m4.metric("corr", fmt_value(monitor_corr))
    m5.metric("half-life (h)", fmt_value(monitor_half_life))
    m6.metric("ultima atualizacao", last_update_str)

    z_tail = zscore.tail(int(n_points)).reset_index()
    z_tail.columns = ["time", "z"]

    base_chart = (
        alt.Chart(z_tail)
        .mark_line(color=PALETTE["accent"], strokeWidth=2)
        .encode(
            x=alt.X("time:T", title="Tempo"),
            y=alt.Y("z:Q", title="Rolling Z-score"),
            tooltip=["time:T", alt.Tooltip("z:Q", format=".2f")],
        )
        .properties(height=320)
    )
    entry_df = pd.DataFrame({"y": [entry_z, -entry_z]})
    exit_df = pd.DataFrame({"y": [exit_z, -exit_z]})
    entry_rules = alt.Chart(entry_df).mark_rule(color="#f59e0b", strokeDash=[6, 4]).encode(y="y:Q")
    exit_rules = alt.Chart(exit_df).mark_rule(color="#94a3b8", strokeDash=[2, 2]).encode(y="y:Q")
    st.altair_chart(alt.layer(base_chart, entry_rules, exit_rules).interactive(), use_container_width=True)

    z_scanner = None
    if isinstance(signals_df, pd.DataFrame) and not signals_df.empty:
        match = signals_df[signals_df["pair"] == pair_key]
        if not match.empty:
            z_scanner = float(match["z"].iloc[0])
            if scanner_last_ts is None and "last_candle_ts" in match.columns:
                scanner_last_ts = ensure_utc(match["last_candle_ts"].iloc[0])

    diff = None
    if z_scanner is not None:
        diff = current_z - z_scanner
    if diff is not None and abs(diff) > 1e-6:
        st.warning("Divergencia detectada: verifique timestamp/intervalo/fechamento de candle.")

    # Manual test: run scan, select a pair here, confirm z_monitor == z_scanner (diff ~ 0).
    with st.expander("Debug (opcional)"):
        st.json(
            {
                "pair_key": pair_key,
                "z_scanner": z_scanner,
                "z_monitor": current_z,
                "diff": diff,
                "interval": monitor_interval,
                "window": monitor_window,
                "n_candles": monitor_n_candles,
                "use_log": monitor_use_log,
                "ddof": monitor_ddof,
                "beta": monitor_beta,
                "last_candle_scanner": fmt_ts(scanner_last_ts),
                "last_candle_monitor": fmt_ts(last_update),
            }
        )

    st.markdown("### EM POSIÇÃO")
    st.markdown(f"**Condição de saída:** {exit_condition}")
    st.markdown(f"**Sinal de saída agora:** {'SIM' if exit_now else 'NAO'}")


def main():
    capital = 10_000.0
    risk_per_trade = 0.2

    try:
        ranked_universe = cached_ranked_universe()
        canonical_map = cached_canonical_map()
    except Exception as e:
        st.error(f"Erro ao carregar perps da Hyperliquid: {e}")
        return

    total_perps = len(ranked_universe)
    if total_perps == 0:
        st.error("API nao retornou perps para montar o universo.")
        return
    if not canonical_map:
        st.error("Catalogo de symbols vazio. Tente atualizar os dados.")
        return

    max_rank = max(1, total_perps)
    default_end = min(50, max_rank)

    with st.sidebar:
        st.header("Menu")
        refresh_click = st.button("Atualizar dados agora", use_container_width=True, key="sidebar_refresh")

        st.divider()
        st.header("Universo")
        rank_start, rank_end = st.slider(
            "Intervalo de ranks por volume (1 = mais negociada)",
            min_value=1,
            max_value=max_rank,
            value=(1, default_end),
            step=1,
            help="Ex.: escolha 20-60 para pular as perps mais negociadas.",
        )
        st.caption(
            f"Total de perps: {total_perps}. Ranks selecionados: {rank_start}-{min(rank_end, total_perps)}."
        )

        st.divider()
        st.header("Configuracao")
        interval = st.selectbox("Intervalo de candles", ["1h", "4h", "15m"], index=0)
        capital = st.number_input(
            "Capital inicial (USDT)",
            min_value=1000.0,
            max_value=1_000_000.0,
            value=10_000.0,
            step=1000.0,
        )

        with st.expander("⚙️ Parâmetros da Estratégia", expanded=False):
            corr_min = st.slider(
                "Correlacao minima (log-ret)",
                min_value=0.0,
                max_value=1.0,
                value=0.85,
                step=0.01,
                help="Filtro aplicado no B quando solicitado e no ranking por universo.",
            )
            window = st.slider("Janela do rolling Z-score", min_value=50, max_value=500, value=200, step=25)
            entry_z = st.slider("Entrada (|Z| =)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)
            exit_z = st.slider("Saida (|Z| =)", min_value=0.0, max_value=1.5, value=0.5, step=0.1)
            risk_per_trade = st.slider(
                "Tamanho da ordem (% do capital)",
                min_value=0.05,
                max_value=1.0,
                value=0.2,
                step=0.05,
                help="Fracao do capital usada em cada posicao de pairtrade.",
            )

    if refresh_click:
        clear_caches()
        st.rerun()

    top_coins = ranked_universe.iloc[rank_start - 1 : rank_end]["coin"].tolist()
    if not top_coins:
        st.error("Nenhum perp no intervalo selecionado.")
        return

    st.caption(
        f"Universo atual: ranks {rank_start}-{rank_end} (1 = mais negociada) usando volume notional 24h."
    )

    tab_pair, tab_universe, tab_signals, tab_positions = st.tabs(
        ["Backtest Par", "Backtest Universo", "Sinais Ativos", "Posições Ativas"]
    )

    with tab_pair:
        render_pair_tab(
            top_coins=top_coins,
            interval=interval,
            corr_min=corr_min,
            window=window,
            entry_z=entry_z,
            exit_z=exit_z,
            capital=capital,
            risk_per_trade=risk_per_trade,
            rank_start=rank_start,
            rank_end=rank_end,
            canonical_map=canonical_map,
        )

    with tab_universe:
        render_universe_tab(
            top_coins=top_coins,
            interval=interval,
            corr_min=corr_min,
            window=window,
            entry_z=entry_z,
            exit_z=exit_z,
            capital=capital,
            risk_per_trade=risk_per_trade,
        )

    with tab_signals:
        render_signals_tab(
            top_coins=top_coins,
            interval=interval,
            window=window,
            entry_z=entry_z,
            canonical_map=canonical_map,
        )

    with tab_positions:
        render_positions_tab(
            interval=interval,
            window=window,
            entry_z=entry_z,
            exit_z=exit_z,
            canonical_map=canonical_map,
        )


if __name__ == "__main__":
    main()

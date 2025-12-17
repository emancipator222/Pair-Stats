from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
try:
    from statsmodels.tsa.stattools import coint
except Exception:  # pragma: no cover
    coint = None  # type: ignore

from .time_utils import ensure_utc_index

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_TIMEOUT = 10

INTERVAL_MS = {
    "1h": 60 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

DEFAULT_N_CANDLES_BT = 5000


@lru_cache(maxsize=1)
def get_requests_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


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
    resp = session.post(HL_INFO_URL, json=payload, timeout=HL_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError(f"No candles returned for {coin}")
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    df = df.set_index("time").sort_index()
    return df[["close"]]


def compute_half_life_from_z(zscore: pd.Series, entry_z: float, interval: str) -> float:
    z = zscore.dropna().values
    if len(z) == 0:
        return float("nan")

    bar_hours = INTERVAL_MS[interval] / 3600000.0
    durations = []
    in_excursion = False
    entry_idx = 0
    entry_sign = 0.0

    for i, z_val in enumerate(z):
        if not in_excursion:
            if abs(z_val) >= entry_z:
                in_excursion = True
                entry_idx = i
                entry_sign = 1.0 if z_val >= 0 else -1.0
        else:
            if z_val * entry_sign <= 0:
                durations.append(i - entry_idx)
                in_excursion = False
                entry_sign = 0.0

    if not durations:
        return float("nan")

    half_life_bars = float(np.mean(durations))
    return half_life_bars * bar_hours


def compute_pair_metrics(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int = 200,
    entry_z: float = 2.0,
    interval: str = "1h",
    do_coint: bool = True,
) -> Tuple[Dict[str, float], pd.Series, pd.Series]:
    series_a = series_a.copy()
    series_b = series_b.copy()
    series_a.index = ensure_utc_index(series_a.index)
    series_b.index = ensure_utc_index(series_b.index)
    df = pd.concat(
        [series_a.rename("a"), series_b.rename("b")],
        axis=1,
        join="inner",
    ).dropna()
    if len(df) < window + 10:
        raise ValueError("Not enough overlapping data for this window length")

    log_a = np.log(df["a"])
    log_b = np.log(df["b"])

    ret_a = log_a.diff().dropna()
    ret_b = log_b.diff().dropna()
    corr = ret_a.corr(ret_b)

    coint_t = float("nan")
    coint_pvalue = float("nan")
    if do_coint and coint is not None:
        coint_t, coint_pvalue, _ = coint(log_a, log_b)

    beta = np.polyfit(log_b, log_a, 1)[0]

    ratio = np.exp(log_a - beta * log_b)
    ratio = ratio.dropna()
    roll_mean = ratio.rolling(window).mean()
    roll_std = ratio.rolling(window).std()
    zscore = (ratio - roll_mean) / roll_std

    current_z = float(zscore.iloc[-1])

    ratio_ret = np.log(ratio).diff().dropna()
    vol = float(ratio_ret.std())

    half_life_hours = compute_half_life_from_z(zscore, entry_z=entry_z, interval=interval)

    metrics = {
        "n_points": int(len(df)),
        "correlation": float(corr),
        "coint_t": float(coint_t),
        "coint_pvalue": float(coint_pvalue),
        "beta": float(beta),
        "current_zscore": current_z,
        "volatility": float(vol),
        "half_life_hours": float(half_life_hours),
    }
    return metrics, ratio, zscore

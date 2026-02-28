from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .http_client import DEFAULT_TIMEOUT, post_json
from .metrics import INTERVAL_MS, compute_pair_metrics
from .time_utils import ensure_utc

HL_INFO_URL = "https://api.hyperliquid.xyz/info"


def _trim_to_closed_candle(series: pd.Series, interval: str) -> pd.Series:
    if series.empty or interval not in INTERVAL_MS:
        return series
    last_ts = series.index.max()
    if last_ts is None or pd.isna(last_ts):
        return series
    interval_ms = INTERVAL_MS[interval]
    now = pd.Timestamp.now(tz="UTC")
    if last_ts + pd.Timedelta(milliseconds=interval_ms) > now:
        return series.iloc[:-1]
    return series


def fetch_candles(coin: str, interval: str, n_candles: int) -> pd.Series:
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
    resp = post_json(HL_INFO_URL, payload, timeout=DEFAULT_TIMEOUT)
    data = resp.json()
    df = pd.DataFrame(data)
    if df.empty:
        raise ValueError("no_candles")
    df["time"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["close"] = df["c"].astype(float)
    df = df.set_index("time").sort_index()
    return _trim_to_closed_candle(df["close"], interval)


def _classify_fetch_error(exc: Exception) -> Tuple[str, str]:
    if isinstance(exc, ValueError) and "no_candles" in str(exc):
        return "no_candles", "Sem candles retornados"
    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if status == 429:
            return "rate_limited", "HTTP 429"
        if status in {500, 502, 503}:
            return "fetch_error_500", f"HTTP {status}"
        return "fetch_error_other", f"HTTP {status}"
    return "fetch_error_other", str(exc)


def fetch_prices_for_assets(
    assets: List[str],
    interval: str,
    n_candles: int,
    max_workers: int = 6,
    fetch_fn=None,
) -> Tuple[Dict[str, pd.Series], List[Dict]]:
    results: Dict[str, pd.Series] = {}
    failures: List[Dict] = []

    fetch = fetch_fn or (lambda coin: fetch_candles(coin, interval=interval, n_candles=n_candles))

    def load(coin: str) -> Tuple[str, Optional[pd.Series], Optional[str], Optional[str]]:
        try:
            series = fetch(coin)
            if series is None or series.empty:
                return coin, None, "no_candles", "Serie vazia"
            return coin, series, None, None
        except Exception as exc:
            reason, details = _classify_fetch_error(exc)
            return coin, None, reason, details

    bounded_workers = max(1, min(max_workers, 8))
    workers = min(bounded_workers, max(1, len(assets)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(load, a): a for a in assets}
        for fut in as_completed(future_map):
            coin, series, reason, details = fut.result()
            if reason:
                failures.append(
                    {
                        "asset": coin,
                        "pair": "",
                        "reason": reason,
                        "details": details or "",
                    }
                )
            else:
                results[coin] = series

    return results, failures


def compute_signal_for_pair(
    asset_a: str,
    asset_b: str,
    series_map: Dict[str, pd.Series],
    window: int,
    entry_z: float,
    interval: str,
    use_log: bool = True,
    ddof: int = 1,
) -> Dict:
    if asset_a not in series_map or asset_b not in series_map:
        return {"status": "no_candles", "details": "Ativo sem serie carregada"}

    series_a = series_map[asset_a]
    series_b = series_map[asset_b]
    if len(series_a) < window + 10 or len(series_b) < window + 10:
        return {"status": "insufficient_length_for_window", "details": "Serie curta para o window"}

    try:
        cfg = {
            "window": window,
            "entry_z": entry_z,
            "interval": interval,
            "use_log": use_log,
            "ddof": ddof,
        }
        metrics, _ratio, zscore = compute_pair_metrics(
            series_a,
            series_b,
            cfg=cfg,
            do_coint=False,
        )
    except Exception as exc:
        return {"status": "insufficient_length_for_window", "details": str(exc)}

    z = float(metrics["current_zscore"])
    signal = "NO SIGNAL"
    if z >= entry_z:
        signal = "SHORT A / LONG B"
    elif z <= -entry_z:
        signal = "LONG A / SHORT B"

    last_candle_ts = ensure_utc(metrics.get("last_candle_ts"))
    updated_at = last_candle_ts
    if updated_at is None or pd.isna(updated_at):
        updated_at = ensure_utc(series_a.dropna().index.max())
    abs_z = abs(z)

    return {
        "status": "ok",
        "z": z,
        "abs_z": abs_z,
        "beta": metrics["beta"],
        "corr": metrics["correlation"],
        "half_life_h": metrics["half_life_hours"],
        "signal": signal,
        "updated_at": updated_at,
        "last_candle_ts": last_candle_ts,
    }

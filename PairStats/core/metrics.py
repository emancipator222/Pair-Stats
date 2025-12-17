from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .time_utils import ensure_utc, ensure_utc_index

try:
    from statsmodels.tsa.stattools import coint
except Exception:  # pragma: no cover
    coint = None  # type: ignore

INTERVAL_MS = {
    "1h": 60 * 60 * 1000,
    "15m": 15 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}

PairCalcConfig = Dict[str, Any]


def _align_price_series(series_a: pd.Series, series_b: pd.Series) -> pd.DataFrame:
    series_a = series_a.copy()
    series_b = series_b.copy()
    series_a.index = ensure_utc_index(series_a.index)
    series_b.index = ensure_utc_index(series_b.index)
    return (
        pd.concat(
            [series_a.rename("a"), series_b.rename("b")],
            axis=1,
            join="inner",
        )
        .dropna()
        .copy()
    )


def _spread_from_aligned(df: pd.DataFrame, beta: float, use_log: bool) -> pd.Series:
    if use_log:
        log_a = np.log(df["a"])
        log_b = np.log(df["b"])
        spread = np.exp(log_a - beta * log_b)
    else:
        spread = df["a"] - beta * df["b"]
    return spread.dropna()


def compute_spread_series(
    prices_a: pd.Series,
    prices_b: pd.Series,
    beta: float,
    use_log: bool = True,
) -> pd.Series:
    """
    Spread/ratio series aligned by timestamp (inner join).
    """
    df = _align_price_series(prices_a, prices_b)
    return _spread_from_aligned(df, beta=beta, use_log=use_log)


def compute_z_series(
    prices_a: pd.Series,
    prices_b: pd.Series,
    window: int,
    beta: float,
    use_log: bool = True,
    ddof: int = 1,
) -> pd.Series:
    """
    Rolling Z-score series for the pair spread/ratio.
    """
    spread = compute_spread_series(prices_a, prices_b, beta=beta, use_log=use_log)
    roll_mean = spread.rolling(window).mean()
    roll_std = spread.rolling(window).std(ddof=ddof)
    return (spread - roll_mean) / roll_std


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
    cfg: Optional[PairCalcConfig] = None,
    window: int = 200,
    entry_z: float = 2.0,
    interval: str = "1h",
    do_coint: bool = True,
    use_log: bool = True,
    ddof: int = 1,
    beta_override: Optional[float] = None,
) -> Tuple[Dict[str, float], pd.Series, pd.Series]:
    if cfg is not None and not isinstance(cfg, dict):
        window = int(cfg)
        cfg = None

    if cfg:
        window = int(cfg.get("window", window))
        entry_z = float(cfg.get("entry_z", entry_z))
        interval = str(cfg.get("interval", interval))
        if "use_log" in cfg:
            use_log = bool(cfg["use_log"])
        if "ddof" in cfg:
            ddof = int(cfg["ddof"])

    df = _align_price_series(series_a, series_b)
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

    if beta_override is None:
        beta = np.polyfit(log_b, log_a, 1)[0]
    else:
        beta = float(beta_override)

    ratio = _spread_from_aligned(df, beta=beta, use_log=use_log)
    roll_mean = ratio.rolling(window).mean()
    roll_std = ratio.rolling(window).std(ddof=ddof)
    zscore = (ratio - roll_mean) / roll_std

    zscore_clean = zscore.dropna()
    current_z = float(zscore_clean.iloc[-1]) if not zscore_clean.empty else float("nan")

    if use_log:
        ratio_ret = np.log(ratio).diff().dropna()
    else:
        ratio_ret = ratio.pct_change().dropna()
    vol = float(ratio_ret.std()) if not ratio_ret.empty else float("nan")

    half_life_hours = compute_half_life_from_z(zscore, entry_z=entry_z, interval=interval)
    last_candle_ts = ensure_utc(df.index.max()) if not df.empty else pd.NaT

    metrics = {
        "n_points": int(len(df)),
        "correlation": float(corr),
        "coint_t": float(coint_t),
        "coint_pvalue": float(coint_pvalue),
        "beta": float(beta),
        "current_zscore": current_z,
        "volatility": float(vol),
        "half_life_hours": float(half_life_hours),
        "last_candle_ts": last_candle_ts,
    }
    return metrics, ratio, zscore

from typing import Any

import pandas as pd


def ensure_utc(ts: Any):
    t = pd.to_datetime(ts, utc=False, errors="coerce")
    if isinstance(t, pd.DatetimeIndex):
        return t.tz_convert("UTC") if t.tz is not None else t.tz_localize("UTC")
    if isinstance(t, pd.Series):
        return t.dt.tz_convert("UTC") if t.dt.tz is not None else t.dt.tz_localize("UTC")
    if t is pd.NaT or pd.isna(t):
        return t
    if getattr(t, "tzinfo", None) is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def ensure_utc_col(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, errors="coerce")
    if getattr(s.dt, "tz", None) is None:
        return s.dt.tz_localize("UTC")
    return s.dt.tz_convert("UTC")


def ensure_utc_index(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index, errors="coerce")
    if getattr(idx, "tz", None) is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")

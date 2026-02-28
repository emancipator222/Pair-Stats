from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .http_client import post_json

HL_INFO_URL = "https://api.hyperliquid.xyz/info"


@lru_cache(maxsize=1)
def fetch_meta_and_ctxs() -> Tuple[dict, list]:
    resp = post_json(HL_INFO_URL, {"type": "metaAndAssetCtxs"})
    data = resp.json()
    if not isinstance(data, list) or len(data) != 2:
        raise ValueError("Unexpected metaAndAssetCtxs response format")
    return data[0], data[1]


@lru_cache(maxsize=1)
def get_canonical_map() -> Dict[str, str]:
    universe, _ctxs = fetch_meta_and_ctxs()
    assets = universe.get("universe", [])
    return {asset["name"].lower(): asset["name"] for asset in assets if "name" in asset}


def canonicalize_symbol(token: str, canonical_map: Dict[str, str]) -> Optional[str]:
    cleaned = token.strip()
    if not cleaned:
        return None
    return canonical_map.get(cleaned.lower())


def get_ranked_universe_df() -> pd.DataFrame:
    universe, ctxs = fetch_meta_and_ctxs()
    assets = universe.get("universe", [])
    coins = [asset.get("name", "") for asset in assets]
    vols = [float(ctx.get("dayNtlVlm", 0.0)) for ctx in ctxs]
    df = pd.DataFrame({"coin": coins, "dayNtlVlm": vols})
    df = df.sort_values("dayNtlVlm", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df[["rank", "coin", "dayNtlVlm"]]

import time
from functools import lru_cache
from typing import Iterable, Optional, Tuple

import requests

DEFAULT_TIMEOUT: Tuple[float, float] = (3.0, 10.0)
DEFAULT_BACKOFF: Tuple[float, float, float] = (0.5, 1.0, 2.0)
RETRY_STATUS = {429, 500, 502, 503}


@lru_cache(maxsize=1)
def get_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _backoff_delay(attempt: int, backoff: Iterable[float]) -> float:
    delays = list(backoff)
    if not delays:
        return 0.0
    if attempt < len(delays):
        return delays[attempt]
    return delays[-1]


def post_json(
    url: str,
    payload: dict,
    timeout: Tuple[float, float] = DEFAULT_TIMEOUT,
    max_retries: int = 3,
    backoff: Iterable[float] = DEFAULT_BACKOFF,
    session: Optional[requests.Session] = None,
) -> requests.Response:
    sess = session or get_session()
    max_retries = max(1, int(max_retries))
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            resp = sess.post(url, json=payload, timeout=timeout)
            if resp.status_code in RETRY_STATUS and attempt < max_retries - 1:
                time.sleep(_backoff_delay(attempt, backoff))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status not in RETRY_STATUS:
                raise
            if attempt < max_retries - 1:
                time.sleep(_backoff_delay(attempt, backoff))
                continue
            raise

    if last_exc:
        raise last_exc
    raise RuntimeError("post_json failed without returning a response")

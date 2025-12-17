import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_ACTIVE_PATH = Path("data") / "active_positions.json"
DEFAULT_CLOSED_PATH = Path("data") / "closed_positions.json"


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _atomic_write(data: List[Dict], path: Path) -> None:
    _ensure_dir(path)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def load_positions(path: Path = DEFAULT_ACTIVE_PATH) -> List[Dict]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []


def save_positions(positions: List[Dict], path: Path = DEFAULT_ACTIVE_PATH) -> None:
    _atomic_write(positions, path)


def append_position(position: Dict, path: Path = DEFAULT_ACTIVE_PATH) -> None:
    positions = load_positions(path)
    positions.append(position)
    save_positions(positions, path)


def close_position(
    position_id: str,
    active_path: Path = DEFAULT_ACTIVE_PATH,
    closed_path: Path = DEFAULT_CLOSED_PATH,
) -> Optional[Dict]:
    positions = load_positions(active_path)
    remaining: List[Dict] = []
    closed: Optional[Dict] = None

    for pos in positions:
        if pos.get("id") == position_id and closed is None:
            closed = pos
            continue
        remaining.append(pos)

    if closed is None:
        return None

    save_positions(remaining, active_path)

    closed_positions = load_positions(closed_path)
    closed_positions.append(closed)
    save_positions(closed_positions, closed_path)
    return closed

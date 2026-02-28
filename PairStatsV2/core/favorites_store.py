import json
import os
import tempfile
from pathlib import Path
from typing import List, Dict

DEFAULT_FAV_PATH = Path(".data") / "favoritos_pares.json"


def _ensure_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_favorites(path: Path = DEFAULT_FAV_PATH) -> List[Dict]:
    """
    Carrega a lista de favoritos do disco. Se nao existir, retorna lista vazia.
    """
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


def save_favorites(favorites: List[Dict], path: Path = DEFAULT_FAV_PATH) -> None:
    """
    Salva a lista de favoritos de forma atomica para evitar corrupcao.
    """
    _ensure_dir(path)
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
        json.dump(favorites, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def dedup_favorites(favorites: List[Dict]) -> List[Dict]:
    seen = set()
    deduped: List[Dict] = []
    for fav in favorites:
        a = str(fav.get("a", "")).strip()
        b = str(fav.get("b", "")).strip()
        if not a or not b:
            continue
        key = (a.lower(), b.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(
            {
                "a": a,
                "b": b,
                "enabled": bool(fav.get("enabled", True)),
                "tag": fav.get("tag", "") or "",
                "notes": fav.get("notes", "") or "",
            }
        )
    return deduped

"""Persist the capture-relative regions marked for a game's OCR layout."""

import json
from tempfile import NamedTemporaryFile
from pathlib import Path

from core.live.live_translation import WindowCrop


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _coordinates(crop):
    return [crop.left, crop.top, crop.right, crop.bottom]


def _read_crop(coordinates):
    left, top, right, bottom = coordinates
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Invalid saved crop coordinates")
    return WindowCrop(left, top, right, bottom)


def load_layout(root, game_id, mode):
    data = _read(root / f"{game_id}-{mode}.json")
    if not isinstance(data, dict):
        return {}
    crops = {}
    for index, item in data.items():
        try:
            crop = _read_crop(item["region"])
            name = _read_crop(item["speaker_box"]) if item.get("speaker_box") is not None else None
            if index in {"0", "1", "2"}:
                crops[int(index)] = WindowCrop(*_coordinates(crop), speaker_box=name)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return crops


def save_layout(root, game_id, mode, crops):
    _write(root / f"{game_id}-{mode}.json", {
        index: {
            "region": _coordinates(crop),
            "speaker_box": _coordinates(crop.speaker_box) if crop.speaker_box is not None else None,
        } for index, crop in crops.items()
    })


def load_desktop_selection(root):
    value = _read(root / "desktop-selection.json")
    return value if isinstance(value, str) else None


def save_desktop_selection(root, game_id):
    _write(root / "desktop-selection.json", game_id)


def load_desktop_script_selection(root):
    value = _read(root / "desktop-script-selection.json")
    return value if isinstance(value, str) else None


def save_desktop_script_selection(root, game_id):
    _write(root / "desktop-script-selection.json", game_id)

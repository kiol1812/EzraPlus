"""Announcements shown at the top of the page, managed by root with `lab-status announce`."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

DEFAULT_FILE = "/etc/lab/announcements.json"
LEVELS = ("info", "warn")


def announcements_file() -> Path:
    return Path(os.getenv("LAB_ANNOUNCEMENTS_FILE") or DEFAULT_FILE)


def parse_time(text: str) -> float:
    """Local time as "YYYY-MM-DD HH:MM" (or just the date, meaning midnight)."""
    for layout in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text.strip(), layout).timestamp()
        except ValueError:
            continue
    raise ValueError(f"invalid time {text!r}; use e.g. 2026-12-06 12:00")


def load(file: Optional[Path] = None) -> List[dict]:
    try:
        items = json.loads((file or announcements_file()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return items if isinstance(items, list) else []


def save(items: List[dict], file: Optional[Path] = None) -> None:
    file = file or announcements_file()
    temporary = file.with_name(file.name + ".new")
    temporary.write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.chmod(0o644)
    temporary.replace(file)


def active(items: List[dict], now: Optional[float] = None) -> List[dict]:
    now = time.time() if now is None else now
    return [
        item
        for item in items
        if item.get("start", 0) <= now
        and (item.get("end") is None or now < item["end"])
    ]


def add(
    text: str,
    start: Optional[float] = None,
    end: Optional[float] = None,
    level: str = "info",
    file: Optional[Path] = None,
) -> dict:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}")
    start = time.time() if start is None else start
    if end is not None and end <= start:
        raise ValueError("the end must be after the start")
    items = load(file)
    item = {
        "id": max((i.get("id", 0) for i in items), default=0) + 1,
        "text": text.strip(),
        "level": level,
        "start": start,
        "end": end,
        "created": time.time(),
    }
    # Expired announcements are dropped whenever the file is written.
    save(
        [i for i in items if i.get("end") is None or i["end"] > time.time()] + [item],
        file,
    )
    return item


def remove(announcement_id: Optional[int], file: Optional[Path] = None) -> int:
    """Remove one announcement, or all of them when announcement_id is None."""
    items = load(file)
    kept = (
        []
        if announcement_id is None
        else [i for i in items if i.get("id") != announcement_id]
    )
    save(kept, file)
    return len(items) - len(kept)

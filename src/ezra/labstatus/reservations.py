"""GPU reservations: a shared calendar of who plans to use the GPU when.

They are a courtesy, not enforced: gpu-lease only prints a reminder when someone
takes a lease during another person's reservation.
"""

import hashlib
import json
import secrets
import time
from pathlib import Path
from typing import Dict, List, Optional

from ezra.gpu.gpu_lease import lease_dir

MAX_NAME = 40
MAX_NOTE = 200
MAX_DAYS = 7
AHEAD_DAYS = 30
# Exported for gpu-lease: running now, or starting within this many seconds.
EXPORT_AHEAD_SECONDS = 3600
# Not *.json and not *.tmp, so gpu-lease never mistakes it for a lease.
EXPORT_NAME = ".reservations"


class ReservationError(ValueError):
    pass


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token() -> str:
    return secrets.token_urlsafe(16)


def validate(data: object, total_mib: int, now: Optional[float] = None) -> Dict:
    now = time.time() if now is None else now
    if not isinstance(data, dict):
        raise ReservationError("格式錯誤")
    name = str(data.get("name") or "").strip()
    note = str(data.get("note") or "").strip()
    if not name or len(name) > MAX_NAME:
        raise ReservationError(f"名字必填，最多 {MAX_NAME} 字")
    if len(note) > MAX_NOTE:
        raise ReservationError(f"備註最多 {MAX_NOTE} 字")
    try:
        vram_mib = int(float(data.get("vram_gib")) * 1024)
        start, end = float(data.get("start")), float(data.get("end"))
    except (TypeError, ValueError):
        raise ReservationError("請填寫用量與起訖時間")
    if not 0 < vram_mib <= total_mib:
        raise ReservationError(f"用量需介於 0 與 {total_mib / 1024:.0f} GiB 之間")
    if end <= start:
        raise ReservationError("結束時間必須晚於開始時間")
    if end <= now:
        raise ReservationError("時段已經過去")
    if end - start > MAX_DAYS * 86400:
        raise ReservationError(f"一次最多預約 {MAX_DAYS} 天")
    if start > now + AHEAD_DAYS * 86400:
        raise ReservationError(f"最多預約 {AHEAD_DAYS} 天內的時段")
    return {
        "name": name,
        "note": note,
        "vram_mib": vram_mib,
        "start": start,
        "end": end,
    }


def conflicts(new: Dict, existing: List[Dict], total_mib: int) -> List[Dict]:
    """Overlapping reservations, if together with the new one they exceed the GPU.

    The peak load inside the new slot is found by sweeping the overlapping starts.
    """
    overlapping = [
        r for r in existing if r["start"] < new["end"] and new["start"] < r["end"]
    ]
    points = [new["start"]] + [
        r["start"] for r in overlapping if r["start"] > new["start"]
    ]
    for point in points:
        load = new["vram_mib"] + sum(
            r["vram_mib"] for r in overlapping if r["start"] <= point < r["end"]
        )
        if load > total_mib:
            return overlapping
    return []


def public(row: Dict) -> Dict:
    return {key: row[key] for key in ("id", "name", "note", "vram_mib", "start", "end")}


def export(
    rows: List[Dict], directory: Optional[Path] = None, now: Optional[float] = None
) -> bool:
    """Write the reservations gpu-lease should know about; True if the file changed."""
    now = time.time() if now is None else now
    relevant = [
        public(r)
        for r in rows
        if r["end"] > now and r["start"] < now + EXPORT_AHEAD_SECONDS
    ]
    path = (directory or lease_dir()) / EXPORT_NAME
    text = json.dumps(relevant, ensure_ascii=False)
    try:
        if path.read_text(encoding="utf-8") == text:
            return False
    except OSError:
        pass
    temporary = path.with_name(EXPORT_NAME + ".new")
    temporary.write_text(text, encoding="utf-8")
    temporary.chmod(0o644)
    temporary.replace(path)
    return True

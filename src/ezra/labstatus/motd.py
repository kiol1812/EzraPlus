"""Short login message: announcements, GPU summary and reservations from lab-status.

Run at interactive logins (see deploy/fish/lab-login.fish), so it imports little and
gives up quickly: when lab-status does not answer within a second it prints nothing.
"""

import json
import os
import sys
import time
import urllib.request
from typing import List, Optional

from ezra import labenv
from ezra.gpu.gpu_lease import printable

TIMEOUT = 1
MAX_RESERVATIONS = 3


def gib(mib: float) -> str:
    return f"{mib / 1024:.1f} GiB"


def span(start: float, end: float) -> str:
    return (
        f"{time.strftime('%m/%d %H:%M', time.localtime(start))}–"
        f"{time.strftime('%m/%d %H:%M', time.localtime(end))}"
    )


def lines(data: dict, status_url: str) -> List[str]:
    out = [f"公告：{item['text']}" for item in data.get("announcements", [])]
    gpu = data.get("gpu")
    if gpu:
        leases = data.get("leases", [])
        reserved = data.get("reserved_mib", 0)
        out.append(
            f"GPU：已用 {gib(gpu['used_mib'])} / {gib(gpu['total_mib'])}，"
            f"lease {len(leases)} 個共保留 {gib(reserved)}，"
            f"新實驗最多可保留 {gib(max(gpu['total_mib'] - reserved, 0))}"
        )
    now = time.time()
    booked = data.get("reservations", [])
    for item in booked[:MAX_RESERVATIONS]:
        current = "（進行中）" if item["start"] <= now else ""
        out.append(
            f"預約：{item['name']} {gib(item['vram_mib'])} "
            f"{span(item['start'], item['end'])}{current}"
        )
    if len(booked) > MAX_RESERVATIONS:
        out.append(f"另有 {len(booked) - MAX_RESERVATIONS} 筆預約")
    out.append(f"資源狀態頁面：{status_url}")
    return out


def main(status_url: Optional[str] = None) -> int:
    status_url = (
        status_url or os.getenv("STATUS_URL") or labenv.load().get("STATUS_URL")
    )
    if not status_url:
        return 0
    try:
        with urllib.request.urlopen(
            status_url.rstrip("/") + "/api/status", timeout=TIMEOUT
        ) as response:
            data = json.loads(response.read())
    except (OSError, ValueError):
        return 0
    try:
        text = lines(data, status_url)
    except (KeyError, TypeError):
        return 0
    # Reservations are typed in by anyone who can reach the page.
    print("\n".join(f"[Lab 708] {printable(line)}" for line in text))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Disk space per filesystem and per member, measured by root and read by the page."""

import json
import os
import pwd
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_FILE = "/var/lib/labstatus/storage.json"
DATA_ROOT = Path("/opt/lab_data")
# Filesystems worth showing; paths on the same device are shown once.
MOUNTS = [
    ("/", "系統"),
    ("/home", "家目錄"),
    ("/opt/lab_data", "實驗資料"),
    ("/var/lib/docker", "Docker（Gitea、W&B）"),
]
DU_SECONDS = 3600
DU_TIMEOUT = 1800


def storage_file() -> Path:
    return Path(os.getenv("LAB_STORAGE_FILE") or DEFAULT_FILE)


def filesystems() -> List[dict]:
    seen: Dict[int, dict] = {}
    for path, label in MOUNTS:
        try:
            device = os.stat(path).st_dev
            stat = os.statvfs(path)
        except OSError:
            continue
        if device in seen:
            seen[device]["labels"].append(label)
            continue
        seen[device] = {
            "path": path,
            "labels": [label],
            "total": stat.f_blocks * stat.f_frsize,
            # Space for non-root users, as df reports it.
            "free": stat.f_bavail * stat.f_frsize,
            "used": (stat.f_blocks - stat.f_bfree) * stat.f_frsize,
        }
    return list(seen.values())


def members() -> List[pwd.struct_passwd]:
    return [
        entry
        for entry in pwd.getpwall()
        if 1000 <= entry.pw_uid < 60000
        and entry.pw_dir.startswith("/home/")
        and not entry.pw_shell.endswith(("nologin", "false"))
    ]


def disk_usage(path: Path) -> Optional[int]:
    """Bytes under path on its own filesystem, or None if it does not exist."""
    if not path.exists():
        return None
    result = subprocess.run(
        ["du", "-s", "-x", "-B1", str(path)],
        capture_output=True,
        text=True,
        timeout=DU_TIMEOUT,
    )
    # du still prints a total when some files cannot be read.
    try:
        return int(result.stdout.split()[0])
    except (IndexError, ValueError):
        return None


def load(file: Optional[Path] = None) -> Optional[dict]:
    try:
        return json.loads((file or storage_file()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def scan(file: Optional[Path] = None, du_seconds: float = DU_SECONDS) -> dict:
    """Refresh the filesystems every run, and members' usage once du_seconds passed."""
    file = file or storage_file()
    previous = load(file) or {}
    now = time.time()
    result = {"time": now, "filesystems": filesystems()}
    if previous.get("members") and now - previous.get("members_time", 0) < du_seconds:
        result["members"] = previous["members"]
        result["members_time"] = previous["members_time"]
    else:
        rows = []
        for entry in members():
            home = disk_usage(Path(entry.pw_dir))
            data = disk_usage(DATA_ROOT / entry.pw_name)
            rows.append({"user": entry.pw_name, "home": home, "data": data})
        rows.sort(key=lambda row: (row["home"] or 0) + (row["data"] or 0), reverse=True)
        result["members"] = rows
        result["members_time"] = time.time()
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.chmod(0o644)
    temporary.replace(file)
    return result

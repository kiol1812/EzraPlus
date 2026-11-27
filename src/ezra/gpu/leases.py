import getpass
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

DEFAULT_LEASE_DIR = "/run/gpu-leases"
SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([gm]i?b?)?\s*$", re.IGNORECASE)


def lease_dir() -> Path:
    return Path(os.getenv("EZRA_GPU_LEASE_DIR", DEFAULT_LEASE_DIR))


def parse_size(text: str) -> int:
    """Parse '20G', '20GiB', '1500M' or '1500' (MiB) into MiB."""
    match = SIZE.match(text)
    if not match:
        raise ValueError(f"invalid size {text!r}; use e.g. 20G or 1500M")
    value, unit = float(match.group(1)), (match.group(2) or "m").lower()
    return int(value * 1024) if unit.startswith("g") else int(value)


@dataclass(frozen=True)
class Lease:
    user: str
    pid: int
    vram_mib: int
    command: str
    started_at: float

    @property
    def path(self) -> Path:
        return lease_dir() / f"{self.user}-{self.pid}.json"

    def describe(self) -> str:
        since = time.strftime("%H:%M", time.localtime(self.started_at))
        return f"{self.user} ({self.command}, {self.vram_mib / 1024:.1f} GiB, since {since})"


def is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # The process exists but belongs to another user.
        return True
    return True


def read_leases() -> List[Lease]:
    leases = []
    try:
        files = sorted(lease_dir().glob("*.json"))
    except OSError:
        return []
    for file in files:
        try:
            leases.append(Lease(**json.loads(file.read_text(encoding="utf-8"))))
        except (OSError, ValueError, TypeError):
            continue
    return leases


def active_leases() -> List[Lease]:
    """Leases whose process is still running; stale or malformed files are ignored."""
    return [lease for lease in read_leases() if is_alive(lease.pid)]


def write_lease(vram_mib: int, command: str, pid: int) -> Lease:
    user = getpass.getuser()
    # The sticky directory only lets users delete their own files, so each user
    # cleans up the stale leases left behind by their own killed wrappers.
    for stale in read_leases():
        if stale.user == user and not is_alive(stale.pid):
            remove_lease(stale)
    lease = Lease(user, pid, vram_mib, command, time.time())
    lease.path.write_text(json.dumps(asdict(lease)), encoding="utf-8")
    return lease


def remove_lease(lease: Lease) -> None:
    try:
        lease.path.unlink()
    except FileNotFoundError:
        pass

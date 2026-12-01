#!/usr/bin/env python3
"""GPU leases for the Lab 708 server (see docs/gpu-lease.md).

Standalone on purpose: it uses only the standard library, so this file can be
copied to /usr/local/bin/gpu-lease or mounted into Gitea Actions job containers.
"""

import argparse
import fcntl
import getpass
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

VERSION = 2
DEFAULT_LEASE_DIR = "/run/gpu-leases"
ADMISSION_LOCK = ".admission.lock"
# Written by lab-status; deliberately not *.json, so it is never read as a lease.
RESERVATIONS = ".reservations"
DEFAULT_WAIT = 120
POLL_SECONDS = 2
# EX_TEMPFAIL: the GPU is busy now, try again later.
EXIT_BUSY = 75
# Terminal control (ESC, C1), bidi, invisible and line-separator characters;
# tabs and newlines are kept.
CONTROL = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u180e\u200b-\u200f\u2028\u2029"
    r"\u202a-\u202e\u2060-\u2069\ufeff]"
)
MIB = 1024 * 1024
SIZE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([gm]i?b?)?\s*$", re.IGNORECASE)
CONTAINER_ID = re.compile(r"/containers/([0-9a-f]{64})/")


def printable(text: str) -> str:
    """Text safe to print in someone else's terminal: lease commands and
    reservations come from other accounts, and escape codes could rewrite the
    screen or the clipboard."""
    return CONTROL.sub("", text)


class Busy(Exception):
    """The requested GPU memory is not available."""


def lease_dir() -> Path:
    return Path(os.getenv("EZRA_GPU_LEASE_DIR", DEFAULT_LEASE_DIR))


def parse_size(text: str) -> int:
    """Parse '20G', '20GiB', '1500M' or '1500' (MiB) into MiB."""
    match = SIZE.match(text)
    if not match:
        raise ValueError(f"invalid size {text!r}; use e.g. 20G or 1500M")
    value, unit = float(match.group(1)), (match.group(2) or "m").lower()
    return int(value * 1024) if unit.startswith("g") else int(value)


# --- GPU and Ollama


@dataclass(frozen=True)
class GpuMemory:
    total_mib: int
    used_mib: int

    @property
    def free_mib(self) -> int:
        return self.total_mib - self.used_mib


def gpu_memory() -> Optional[GpuMemory]:
    """Memory of the first GPU, or None when nvidia-smi is unavailable."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        total, used = result.stdout.splitlines()[0].split(",")
        return GpuMemory(int(total), int(used))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def ollama_root(base_url: Optional[str] = None) -> str:
    """Ollama's native API root, from an OpenAI-style base URL or OLLAMA_HOST."""
    root = base_url or os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    if "://" not in root:
        root = f"http://{root}"
    root = root.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def ollama_request(root: str, path: str, payload: Optional[dict] = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        root + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        return json.loads(response.read() or b"{}")


def ollama_loaded(root: str) -> Dict[str, int]:
    """Loaded model name -> VRAM in MiB. Empty when Ollama cannot be reached."""
    try:
        models = ollama_request(root, "/api/ps").get("models", [])
    except (OSError, ValueError, urllib.error.URLError):
        return {}
    return {m["name"]: m.get("size_vram", 0) // MIB for m in models}


def ollama_unload(root: str, model: str) -> bool:
    # Embedding models reject /api/generate, so fall back to /api/embed.
    for path, payload in (
        ("/api/generate", {"model": model, "keep_alive": 0}),
        ("/api/embed", {"model": model, "input": [], "keep_alive": 0}),
    ):
        try:
            ollama_request(root, path, payload)
            return True
        except (OSError, ValueError, urllib.error.URLError):
            continue
    return False


# --- Leases


@dataclass(frozen=True)
class Lease:
    owner: str
    source: str
    command: str
    vram_mib: int
    started_at: float
    pid: int
    job: str = ""
    container: str = ""
    version: int = VERSION

    def describe(self) -> str:
        what = f"actions {self.job}" if self.source == "actions" else self.command
        since = time.strftime("%H:%M", time.localtime(self.started_at))
        return printable(
            f"{self.owner} ({what}, {self.vram_mib / 1024:.1f} GiB, since {since})"
        )


def is_held(path: Path) -> bool:
    """A lease is live while some process holds an exclusive flock on its file."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def read_leases() -> List[Tuple[Path, Optional[Lease], bool]]:
    """Every lease file as (path, lease or None if malformed, live)."""
    entries = []
    try:
        files = sorted(lease_dir().glob("*.json"))
    except OSError:
        return []
    for path in files:
        try:
            lease = Lease(**json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            lease = None
        entries.append((path, lease, is_held(path)))
    return entries


def active_leases() -> List[Lease]:
    return [lease for _, lease, live in read_leases() if live and lease]


def remove_stale() -> int:
    """Delete stale lease files this user may delete (own files, or all if dir owner).
    Call it under the admission lock, so in-progress temporary files are left alone."""
    removed = 0
    stale = [path for path, _, live in read_leases() if not live]
    # Temporary files left by a writer that died before renaming its lease.
    stale += [path for path in lease_dir().glob(".*.tmp") if not is_held(path)]
    for path in stale:
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def own_container() -> str:
    """Docker container ID when running inside one, from the mount table."""
    try:
        match = CONTAINER_ID.search(Path("/proc/self/mountinfo").read_text())
    except OSError:
        return ""
    return match.group(1) if match else ""


def origin() -> Tuple[str, str, str]:
    """(owner, source, job) for the lease being taken."""
    actor = os.getenv("GITEA_ACTOR") or os.getenv("GITHUB_ACTOR")
    if actor and (os.getenv("GITEA_ACTIONS") or os.getenv("GITHUB_ACTIONS")):
        repo = os.getenv("GITHUB_REPOSITORY", "?")
        run = os.getenv("GITHUB_RUN_NUMBER", "?")
        return actor, "actions", f"{repo} #{run}"
    return getpass.getuser(), os.getenv("GPU_LEASE_SOURCE", "shell"), ""


def reservations(owner: Optional[str] = None) -> List[dict]:
    """Current or imminent GPU reservations (see lab-status), excluding owner's own."""
    try:
        items = json.loads((lease_dir() / RESERVATIONS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    now = time.time()
    return [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("end", 0) > now
        and (owner is None or str(item.get("name", "")).lower() != owner.lower())
    ]


def describe_reservation(item: dict) -> str:
    span = "-".join(
        time.strftime("%H:%M", time.localtime(item[k])) for k in ("start", "end")
    )
    note = f", {item['note']}" if item.get("note") else ""
    return printable(
        f"{item['name']} ({item['vram_mib'] / 1024:.0f} GiB, {span}{note})"
    )


@contextmanager
def admission_lock(directory: Path) -> Iterator[None]:
    """Serialise check-then-write so two writers cannot claim the same memory."""
    path = directory / ADMISSION_LOCK
    # Never open with O_CREAT when the file may exist: fs.protected_regular forbids
    # that for files owned by someone else in a sticky, world-writable directory.
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def acquire(vram_mib: int, command: str, memory: GpuMemory) -> Tuple[Path, int]:
    """Write and lock a lease file; return its path and the fd holding the lock."""
    directory = lease_dir()
    with admission_lock(directory):
        leases = active_leases()
        available = memory.total_mib - sum(lease.vram_mib for lease in leases)
        if vram_mib > available:
            holders = "; ".join(lease.describe() for lease in leases)
            raise Busy(
                f"{vram_mib / 1024:.1f} GiB requested but only {max(available, 0) / 1024:.1f} "
                f"GiB is unreserved (leases: {holders})."
            )
        remove_stale()
        owner, source, job = origin()
        lease = Lease(
            owner=owner,
            source=source,
            command=command,
            vram_mib=vram_mib,
            started_at=time.time(),
            pid=os.getpid(),
            job=job,
            container=own_container(),
        )
        # Lock a temporary file before renaming it into place, so readers never
        # see a lease file that exists but is not yet locked.
        token = uuid.uuid4().hex[:8]
        temporary = directory / f".{token}.tmp"
        fd = os.open(temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, json.dumps(asdict(lease)).encode())
        path = directory / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', owner)}-{token}.json"
        os.rename(temporary, path)
        return path, fd


def release(path: Path, fd: int) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    os.close(fd)


def wait_for_space(vram_mib: int, timeout: float) -> bool:
    """Wait until the GPU really has the reserved memory free, unloading Ollama models
    if this host can reach Ollama (from job containers the lab-status service does it).
    """
    deadline = time.monotonic() + timeout
    unloaded = False
    while True:
        memory = gpu_memory()
        if memory and memory.free_mib >= vram_mib:
            return True
        if not unloaded:
            root = ollama_root()
            for model in ollama_loaded(root):
                if ollama_unload(root, model):
                    print(f"gpu-lease: unloaded {model} from the GPU", file=sys.stderr)
            unloaded = True
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)


def run(vram: Optional[str], wait: float, command: List[str]) -> int:
    if not command:
        print("gpu-lease run: no command given", file=sys.stderr)
        return 2
    memory = gpu_memory()
    if memory is None:
        print("gpu-lease: nvidia-smi is not available.", file=sys.stderr)
        return 1
    # Without --vram the experiment reserves the whole GPU.
    need = parse_size(vram) if vram else memory.total_mib

    try:
        path, fd = acquire(need, shlex.join(command), memory)
    except Busy as e:
        print(f"gpu-lease: {e}", file=sys.stderr)
        return EXIT_BUSY
    except OSError as e:
        print(f"gpu-lease: cannot write a lease in {lease_dir()}: {e}", file=sys.stderr)
        return 1

    # Reservations are a courtesy, not enforced: remind, then carry on.
    for item in reservations(origin()[0]):
        print(
            f"gpu-lease: note: the GPU is reserved by {describe_reservation(item)}; "
            "please make sure you do not get in their way.",
            file=sys.stderr,
        )

    try:
        if not wait_for_space(need, wait):
            free = (gpu_memory() or memory).free_mib
            # Ollama finishes running requests before it unloads a model.
            loaded = ollama_loaded(ollama_root())
            cause = (
                f"Ollama still has {', '.join(loaded)} loaded, probably because Ezra "
                "is finishing an answer; try again in a minute or pass a longer --wait."
                if loaded
                else "something without a lease is using the GPU."
            )
            print(
                f"gpu-lease: waited {wait:.0f}s but only {free / 1024:.1f} GiB is free; "
                + printable(cause),
                file=sys.stderr,
            )
            return EXIT_BUSY
        # The child inherits the locked fd, so the lease stays live as long as the
        # experiment runs, even if this wrapper is killed.
        process = subprocess.Popen(command, pass_fds=(fd,))
        # Forward SIGTERM (e.g. a cancelled Gitea Actions job) to the experiment.
        signal.signal(signal.SIGTERM, lambda *_: process.terminate())
        while True:
            try:
                code = process.wait()
                # Report death by signal as 128 + N, like a shell does.
                return 128 - code if code < 0 else code
            except KeyboardInterrupt:
                # The child got the same SIGINT; keep waiting for it to exit.
                continue
    finally:
        release(path, fd)


def free() -> int:
    """Print the MiB a new experiment could use: free memory plus what Ollama would
    give up, capped by what the live leases have not reserved. Used by the wrappers."""
    memory = gpu_memory()
    if memory is None:
        return 1
    reserved = sum(lease.vram_mib for lease in active_leases())
    # Ollama models are unloaded for an experiment, so their memory counts as free.
    # From a job container Ollama is unreachable and this stays conservative.
    ollama = sum(ollama_loaded(ollama_root()).values())
    print(max(min(memory.free_mib + ollama, memory.total_mib - reserved), 0))
    return 0


def status() -> int:
    memory = gpu_memory()
    if memory:
        print(
            f"GPU     {memory.used_mib / 1024:.1f} / {memory.total_mib / 1024:.1f} GiB used"
        )
    else:
        print("GPU     nvidia-smi is not available")
    print(f"Leases  ({lease_dir()})")
    leases = active_leases()
    for lease in leases:
        print(f"  {lease.describe()}")
    if not leases:
        print("  none")
    booked = reservations()
    if booked:
        print("Reservations (now or within the hour)")
        for item in booked:
            print(f"  {describe_reservation(item)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gpu-lease", description="Reserve GPU memory for an experiment."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="Show GPU memory and active leases.")
    sub.add_parser("free", help="Print the MiB available to a new experiment.")
    run_parser = sub.add_parser("run", help="Run a command under a GPU lease.")
    run_parser.add_argument(
        "--vram",
        help="GPU memory to reserve, e.g. 20G or 1500M. Default: the whole GPU.",
    )
    run_parser.add_argument(
        "--wait",
        type=float,
        default=DEFAULT_WAIT,
        help=f"Seconds to wait for the memory to be freed. Default {DEFAULT_WAIT}.",
    )
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.action == "status":
        sys.exit(status())
    if args.action == "free":
        sys.exit(free())
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        sys.exit(run(args.vram, args.wait, command))
    except ValueError as e:
        print(f"gpu-lease: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

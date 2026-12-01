import os
import time
import urllib.error
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from .gpu_lease import (
    MIB,
    GpuMemory,
    Lease,
    active_leases,
    describe_reservation,
    gpu_memory,
    lease_dir,
    ollama_loaded,
    ollama_request,
    ollama_root,
    parse_size,
    reservations,
)

# Weights on disk understate what a loaded model takes (KV cache, buffers).
SIZE_FACTOR = 1.2
SIZE_OVERHEAD_MIB = 512
VRAM_VARIABLES = ("EZRA_MODEL_VRAM_MIB", "EZRA_EMBEDDING_VRAM_MIB")
# Warn about reservations starting within this many seconds.
RESERVATION_WARN_SECONDS = 1800


class GpuBusy(Exception):
    """The GPU is reserved for experiments and the model does not fit."""

    def __init__(self, reason: str, need_mib: int, headroom_mib: int):
        super().__init__(reason)
        self.need_mib = need_mib
        self.headroom_mib = headroom_mib


def full_name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def model_size_mib(root: str, model: str) -> Optional[int]:
    """Size of the model's weights on disk, or None if unknown."""
    try:
        models = ollama_request(root, "/api/tags").get("models", [])
    except (OSError, ValueError, urllib.error.URLError):
        return None
    for m in models:
        if m["name"] == full_name(model):
            return m.get("size", 0) // MIB
    return None


@dataclass(frozen=True)
class Snapshot:
    memory: GpuMemory
    leases: List[Lease]
    ollama_models: Dict[str, int]

    @property
    def reserved_mib(self) -> int:
        return sum(lease.vram_mib for lease in self.leases)

    @property
    def ollama_mib(self) -> int:
        return sum(self.ollama_models.values())

    def model_headroom(self) -> int:
        """VRAM a newly loaded model may take without cutting into any lease."""
        total = self.memory.total_mib
        return min(self.memory.free_mib, total - self.reserved_mib - self.ollama_mib)


def take_snapshot(root: str) -> Optional[Snapshot]:
    memory = gpu_memory()
    if memory is None:
        return None
    return Snapshot(memory, active_leases(), ollama_loaded(root))


def explicit_mib(env_var: str) -> Optional[int]:
    """The size set in env_var (MiB, or with a G/M unit), None when unset.
    Leave it unset, not 0, to have the size estimated."""
    value = os.getenv(env_var, "").strip()
    if not value:
        return None
    try:
        mib = parse_size(value)
    except ValueError as e:
        raise ValueError(f"{env_var}: {e}") from None
    if mib < 1:
        raise ValueError(
            f"{env_var}: {value!r} is less than 1 MiB; unset it to estimate the size"
        )
    return mib


class GpuGate:
    """Refuses to load a model onto a GPU that experiments have reserved."""

    def __init__(self, base_url: str, status_url: Optional[str] = None):
        self.root = ollama_root(base_url)
        self.status_url = status_url
        self.warned: Set[int] = set()

    @classmethod
    def from_env(
        cls, base_url: str, status_url: Optional[str] = None
    ) -> Optional["GpuGate"]:
        # No lease directory means the lease system is not installed on this machine.
        if not lease_dir().is_dir():
            return None
        # Fail at startup rather than in the middle of a conversation.
        for variable in VRAM_VARIABLES:
            explicit_mib(variable)
        return cls(base_url, status_url)

    def required_mib(self, model: str, env_var: str) -> Optional[int]:
        explicit = explicit_mib(env_var)
        if explicit is not None:
            return explicit
        size = model_size_mib(self.root, model)
        if size is None:
            return None
        return int(size * SIZE_FACTOR) + SIZE_OVERHEAD_MIB

    def assess(self, model: str, env_var: str) -> Optional[GpuBusy]:
        """None if the model may run now, otherwise why not."""
        snapshot = take_snapshot(self.root)
        if snapshot is None or full_name(model) in snapshot.ollama_models:
            return None
        if not snapshot.leases:
            return None
        # Unknown size: assume it needs the whole GPU rather than risk an OOM.
        need = self.required_mib(model, env_var)
        if need is None:
            need = snapshot.memory.total_mib
        headroom = snapshot.model_headroom()
        if need <= headroom:
            return None
        holders = "; ".join(lease.describe() for lease in snapshot.leases)
        reason = (
            f"The GPU is reserved for experiments: {holders}. {model} needs about "
            f"{need / 1024:.1f} GiB but only {max(headroom, 0) / 1024:.1f} GiB is "
            "available. Try again after the experiment finishes."
        )
        if self.status_url:
            reason += f" Resource status: {self.status_url}"
        return GpuBusy(reason, need, max(headroom, 0))

    def reservation_notice(self, model: str, env_var: str) -> Optional[str]:
        """A warning, once per reservation, when reservations starting soon would
        leave no room for the model once they take their leases."""
        snapshot = take_snapshot(self.root)
        if snapshot is None:
            return None
        now = time.time()
        holders = {lease.owner.lower() for lease in snapshot.leases}
        # A reservation that has started and whose owner holds a lease is already
        # counted in the leases.
        coming = [
            item
            for item in reservations()
            if item.get("start", 0) < now + RESERVATION_WARN_SECONDS
            and not (
                item.get("start", 0) <= now
                and str(item.get("name", "")).lower() in holders
            )
        ]
        new = [item for item in coming if item.get("id") not in self.warned]
        if not new:
            return None
        need = self.required_mib(model, env_var) or snapshot.memory.total_mib
        booked = sum(item.get("vram_mib", 0) for item in coming)
        if need <= snapshot.memory.total_mib - snapshot.reserved_mib - booked:
            return None
        self.warned.update(item.get("id") for item in new)
        who = "; ".join(describe_reservation(item) for item in new)
        notice = (
            f"The GPU is booked soon: {who}. Once that experiment starts, {model} "
            "has to leave the GPU and this conversation stops, possibly in the "
            "middle of a task; the history is kept for later."
        )
        if self.status_url:
            notice += f" Resource status: {self.status_url}"
        return notice

    def check(self, model: str, env_var: str) -> Optional[str]:
        """Return why the model cannot be loaded now, or None if it may run."""
        busy = self.assess(model, env_var)
        return str(busy) if busy else None

    def ensure(self, model: str, env_var: str) -> None:
        busy = self.assess(model, env_var)
        if busy:
            raise busy

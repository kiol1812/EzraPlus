import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import ollama
from .leases import Lease, active_leases, lease_dir
from .nvidia import GpuMemory, gpu_memory

# Weights on disk understate what a loaded model takes (KV cache, buffers).
SIZE_FACTOR = 1.2
SIZE_OVERHEAD_MIB = 512


class GpuBusy(Exception):
    """The GPU is reserved for experiments and the model does not fit."""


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

    def experiment_headroom(self) -> int:
        """VRAM a new experiment may reserve; Ollama models can be unloaded for it."""
        total = self.memory.total_mib
        return min(self.memory.free_mib + self.ollama_mib, total - self.reserved_mib)


def take_snapshot(root: str) -> Optional[Snapshot]:
    memory = gpu_memory()
    if memory is None:
        return None
    return Snapshot(memory, active_leases(), ollama.loaded_models(root))


class GpuGate:
    """Refuses to load a model onto a GPU that experiments have reserved."""

    def __init__(self, base_url: str):
        self.root = ollama.api_root(base_url)

    @classmethod
    def from_env(cls, base_url: str) -> Optional["GpuGate"]:
        # No lease directory means the lease system is not installed on this machine.
        return cls(base_url) if lease_dir().is_dir() else None

    def required_mib(self, model: str, env_var: str) -> Optional[int]:
        if os.getenv(env_var):
            return int(os.environ[env_var])
        size = ollama.model_size_mib(self.root, model)
        if size is None:
            return None
        return int(size * SIZE_FACTOR) + SIZE_OVERHEAD_MIB

    def check(self, model: str, env_var: str) -> Optional[str]:
        """Return why the model cannot be loaded now, or None if it may run."""
        snapshot = take_snapshot(self.root)
        if snapshot is None or ollama.full_name(model) in snapshot.ollama_models:
            return None
        if not snapshot.leases:
            return None
        # Unknown size: assume it needs the whole GPU rather than risk an OOM.
        need = self.required_mib(model, env_var) or snapshot.memory.total_mib
        headroom = snapshot.model_headroom()
        if need <= headroom:
            return None
        holders = "; ".join(lease.describe() for lease in snapshot.leases)
        return (
            f"The GPU is reserved for experiments: {holders}. {model} needs about "
            f"{need / 1024:.1f} GiB but only {max(headroom, 0) / 1024:.1f} GiB is "
            "available. Try again after the experiment finishes."
        )

    def ensure(self, model: str, env_var: str) -> None:
        reason = self.check(model, env_var)
        if reason:
            raise GpuBusy(reason)

import subprocess
from dataclasses import dataclass
from typing import Optional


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

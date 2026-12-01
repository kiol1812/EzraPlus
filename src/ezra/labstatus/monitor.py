import threading
import time
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

from ezra.gpu.gpu_lease import admission_lock, lease_dir, ollama_unload, remove_stale

from . import reservations
from .collector import Collector, LeaseInfo, Process, Snapshot
from .store import Store

TICK_SECONDS = 2
SAMPLE_SECONDS = 30
# A new CUDA context holds almost nothing at first; report it once it allocates.
REPORT_GPU_MIB = 64
PRUNE_SECONDS = 86400
EXPORT_SECONDS = 30


def short(command: str, limit: int = 80) -> str:
    return command if len(command) <= limit else command[: limit - 3] + "..."


def gib(mib: float) -> str:
    return f"{mib / 1024:.1f} GiB"


def duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return "不到 1 分鐘"
    if minutes < 60:
        return f"{minutes} 分鐘"
    return f"{minutes // 60} 小時 {minutes % 60} 分鐘"


class Monitor:
    """Collects snapshots, keeps leases and Ollama in line, and records history."""

    def __init__(
        self, collector: Collector, store: Store, sample_seconds: float = SAMPLE_SECONDS
    ):
        self.collector = collector
        self.sample_seconds = sample_seconds
        self.store = store
        self.latest: Optional[Snapshot] = None
        self.leases: Dict[str, Tuple[str, float]] = {}
        self.seen: Set[Tuple[int, str]] = set()
        self.over: Set[str] = set()
        self.last_sample = 0.0
        # Archive and prune on the first tick, then daily.
        self.last_prune = -float(PRUNE_SECONDS)
        self.last_export = -float(EXPORT_SECONDS)
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                self.tick()
            except Exception as e:
                self.store.add_event("error", f"監控發生錯誤：{e}")
            self.stop.wait(TICK_SECONDS)

    def tick(self) -> None:
        snapshot = self.collector.collect()
        self.maintain(snapshot)
        self.record_events(snapshot)
        self.latest = snapshot
        now = time.monotonic()
        if now - self.last_sample >= self.sample_seconds:
            interval = self.sample_seconds if self.last_sample else 0.0
            self.store.add_sample(snapshot, interval)
            self.last_sample = now
        if now - self.last_export >= EXPORT_SECONDS:
            self.export_reservations()
            self.last_export = now
        if now - self.last_prune >= PRUNE_SECONDS:
            self.store.archive()
            self.store.prune()
            self.last_prune = now

    def export_reservations(self) -> None:
        """Keep the reservations file in the lease directory current for gpu-lease."""
        try:
            reservations.export(self.store.reservations())
        except OSError:
            pass

    def maintain(self, snapshot: Snapshot) -> None:
        if snapshot.stale_leases:
            try:
                with admission_lock(lease_dir()):
                    removed = remove_stale()
            except OSError:
                removed = 0
            if removed:
                self.store.add_event("stale", f"清除 {removed} 個已失效的 lease")

        # Ollama must not sit in memory that experiments have reserved.
        gpu = snapshot.gpu
        ollama = sum(snapshot.ollama_models.values())
        if gpu and snapshot.leases and ollama:
            if gpu.total_mib - snapshot.reserved_mib - ollama < 0:
                for model in list(snapshot.ollama_models):
                    if ollama_unload(self.collector.ollama_root, model):
                        self.store.add_event(
                            "ollama",
                            f"為實驗的 lease 騰出空間，卸載 Ollama 模型 {model}",
                        )

    def record_events(self, snapshot: Snapshot) -> None:
        current = {lease.path: lease for lease in snapshot.leases}
        for path, lease in current.items():
            if path not in self.leases:
                self.store.add_event(
                    "lease_start",
                    f"{lease.owner} 取得 GPU lease：{gib(lease.vram_mib)}（{what(lease)}）",
                )
            # Report once per lease; others were admitted against its reservation.
            if lease.over and path not in self.over:
                self.over.add(path)
                self.store.add_event(
                    "over_lease",
                    f"{lease.owner} 超用 GPU lease：保留 {gib(lease.vram_mib)}，"
                    f"實際使用 {gib(lease.gpu_mib)}（{what(lease)}）",
                )
        for path, (owner, started) in self.leases.items():
            if path not in current:
                self.store.add_event(
                    "lease_end",
                    f"{owner} 的 GPU lease 結束，持續時間：{duration(time.time() - started)}",
                )
        self.leases = {p: (l.owner, l.started_at) for p, l in current.items()}
        self.over &= set(current)

        for process in snapshot.gpu_processes + snapshot.heavy_processes:
            key = (process.pid, process.command)
            if key in self.seen or process.kind != "unknown":
                continue
            if process in snapshot.gpu_processes and process.gpu_mib < REPORT_GPU_MIB:
                continue
            self.seen.add(key)
            self.store.add_event(*describe_unknown(process))
        # Remember a process while it exists, not only while it is in the top list,
        # so one whose CPU hovers around the threshold is reported once.
        self.seen = {key for key in self.seen if Path(f"/proc/{key[0]}").exists()}


def what(lease: LeaseInfo) -> str:
    return f"actions {lease.job}" if lease.source == "actions" else short(lease.command)


def describe_unknown(process: Process) -> Tuple[str, str]:
    who = f"{process.user} 的 {short(process.command, 60)}（PID {process.pid}）"
    if process.gpu_mib:
        return (
            "unregistered_gpu",
            f"未登記的 GPU 使用：{who} 使用 {gib(process.gpu_mib)}，保留量未知",
        )
    return (
        "unregistered_load",
        f"未登記的高負載程序：{who}，CPU {process.cpu_percent:.0f}%、"
        f"RAM {gib(process.rss_mib)}",
    )

import os
import pwd
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ezra.gpu.gpu_lease import Lease, ollama_loaded, read_leases

# A process counts as heavy from (nearly) one full core or 4 GiB of resident memory;
# a single busy thread measures just under 100%.
HEAVY_CPU_PERCENT = 90.0
HEAVY_RSS_MIB = 4096
TOP_PROCESSES = 10
# nvidia-smi counts the CUDA context too, so allow a little over the reservation.
OVER_LEASE_SLACK_MIB = 256
HOST_CONTAINER = re.compile(r"docker-([0-9a-f]{64})\.scope|/docker/([0-9a-f]{64})")
CLOCK_TICKS = os.sysconf("SC_CLK_TCK")
PAGE_MIB = os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)


@dataclass
class Gpu:
    name: str
    total_mib: int
    used_mib: int
    util_percent: int
    temperature_c: int
    power_w: float
    power_limit_w: float


@dataclass
class Host:
    cpu_percent: float
    cpus: int
    load1: float
    ram_total_mib: int
    ram_used_mib: int
    swap_total_mib: int
    swap_used_mib: int


@dataclass
class LeaseInfo:
    path: str
    owner: str
    source: str
    command: str
    job: str
    vram_mib: int
    started_at: float
    container: str
    pid: int
    gpu_mib: int = 0
    # Uses more VRAM than it reserved
    over: bool = False


@dataclass
class Process:
    pid: int
    user: str
    command: str
    # registered (has a lease), ollama, or unknown
    kind: str
    gpu_mib: int = 0
    cpu_percent: float = 0.0
    rss_mib: int = 0
    container: str = ""
    lease_owner: str = ""
    lease_path: str = ""
    # Reserved VRAM of its lease; None means unknown (no lease)
    reserved_mib: Optional[int] = None


@dataclass
class Snapshot:
    time: float
    gpu: Optional[Gpu]
    host: Host
    leases: List[LeaseInfo]
    gpu_processes: List[Process]
    heavy_processes: List[Process]
    ollama_models: Dict[str, int]
    stale_leases: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def reserved_mib(self) -> int:
        return sum(lease.vram_mib for lease in self.leases)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["reserved_mib"] = self.reserved_mib
        return data


def nvidia_query(fields: str, query: str = "--query-gpu") -> List[List[str]]:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"{query}={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        [cell.strip() for cell in line.split(",")]
        for line in result.stdout.splitlines()
        if line.strip()
    ]


def number(text: str, default: float = 0.0) -> float:
    try:
        return float(text)
    except ValueError:
        # nvidia-smi prints "[N/A]" for unsupported fields
        return default


def read_gpu() -> Optional[Gpu]:
    rows = nvidia_query(
        "name,memory.total,memory.used,utilization.gpu,temperature.gpu,"
        "power.draw,power.limit"
    )
    if not rows:
        return None
    name, total, used, util, temp, power, limit = rows[0]
    return Gpu(
        name,
        int(number(total)),
        int(number(used)),
        int(number(util)),
        int(number(temp)),
        number(power),
        number(limit),
    )


def gpu_process_memory() -> Dict[int, int]:
    rows = nvidia_query("pid,used_memory", query="--query-compute-apps")
    return {int(pid): int(number(mem)) for pid, mem in rows if pid.isdigit()}


def meminfo() -> Dict[str, int]:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        values[key] = int(rest.split()[0]) // 1024
    return values


class CpuMeter:
    """CPU usage between consecutive calls, for the host and each process."""

    def __init__(self):
        self.host: Optional[Tuple[int, int]] = None
        self.processes: Dict[int, Tuple[int, float]] = {}

    def host_percent(self) -> float:
        fields = [
            int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]
        ]
        idle, total = fields[3] + fields[4], sum(fields)
        previous, self.host = self.host, (idle, total)
        if previous is None or total == previous[1]:
            return 0.0
        return 100.0 * (1 - (idle - previous[0]) / (total - previous[1]))

    def process_percent(self, pid: int, ticks: int, now: float) -> float:
        previous = self.processes.get(pid)
        self.processes[pid] = (ticks, now)
        if previous is None or now <= previous[1]:
            return 0.0
        return 100.0 * (ticks - previous[0]) / CLOCK_TICKS / (now - previous[1])

    def forget_missing(self, alive: set) -> None:
        self.processes = {p: v for p, v in self.processes.items() if p in alive}


@dataclass
class ProcInfo:
    pid: int
    ppid: int
    uid: int
    ticks: int
    rss_mib: int


def scan_processes() -> Dict[int, ProcInfo]:
    processes = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            uid = entry.stat().st_uid
        except OSError:
            continue
        # The command name in parentheses may contain spaces; split after it.
        fields = stat[stat.rfind(")") + 2 :].split()
        processes[int(entry.name)] = ProcInfo(
            pid=int(entry.name),
            ppid=int(fields[1]),
            uid=uid,
            ticks=int(fields[11]) + int(fields[12]),
            rss_mib=int(int(fields[21]) * PAGE_MIB),
        )
    return processes


def command_line(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return "?"
    return raw.replace(b"\0", b" ").decode(errors="replace").strip() or "?"


def container_of(pid: int) -> str:
    try:
        match = HOST_CONTAINER.search(Path(f"/proc/{pid}/cgroup").read_text())
    except OSError:
        return ""
    return (match.group(1) or match.group(2)) if match else ""


def user_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def ancestors(pid: int, processes: Dict[int, ProcInfo]) -> List[int]:
    chain = []
    while pid in processes and pid not in chain and pid > 1:
        chain.append(pid)
        pid = processes[pid].ppid
    return chain


class Collector:
    def __init__(self, ollama_root: str):
        self.ollama_root = ollama_root
        self.cpu = CpuMeter()

    def collect(self) -> Snapshot:
        now = time.time()
        entries = read_leases()
        leases = [
            LeaseInfo(path=str(path), **lease_fields(lease))
            for path, lease, live in entries
            if live and lease
        ]
        stale = sum(1 for _, _, live in entries if not live)

        processes = scan_processes()
        self.cpu.forget_missing(set(processes))
        # Measure every process each time, so the next sample has a baseline.
        cpu = {
            pid: self.cpu.process_percent(pid, info.ticks, now)
            for pid, info in processes.items()
        }
        gpu_memory = gpu_process_memory()

        def describe(pid: int, gpu_mib: int = 0) -> Process:
            info = processes.get(pid)
            command = command_line(pid)
            container = container_of(pid)
            lease = match_lease(pid, container, leases, processes)
            user = user_name(info.uid) if info else "?"
            if lease:
                kind = "registered"
            elif user == "ollama":
                # The Ollama service and its runners run as the ollama system user.
                kind = "ollama"
            else:
                kind = "unknown"
            return Process(
                pid=pid,
                user=user,
                command=command,
                kind=kind,
                gpu_mib=gpu_mib,
                cpu_percent=round(cpu.get(pid, 0.0), 1),
                rss_mib=info.rss_mib if info else 0,
                container=container,
                lease_owner=lease.owner if lease else "",
                lease_path=lease.path if lease else "",
                reserved_mib=lease.vram_mib if lease else None,
            )

        gpu_processes = [describe(pid, mib) for pid, mib in sorted(gpu_memory.items())]
        for lease in leases:
            lease.gpu_mib = sum(
                p.gpu_mib for p in gpu_processes if p.lease_path == lease.path
            )
            lease.over = lease.gpu_mib > lease.vram_mib + OVER_LEASE_SLACK_MIB

        heavy = sorted(
            (
                pid
                for pid, info in processes.items()
                if pid not in gpu_memory
                and (cpu[pid] >= HEAVY_CPU_PERCENT or info.rss_mib >= HEAVY_RSS_MIB)
            ),
            key=lambda pid: (cpu[pid], processes[pid].rss_mib),
            reverse=True,
        )[:TOP_PROCESSES]

        return Snapshot(
            time=now,
            gpu=read_gpu(),
            host=read_host(self.cpu),
            leases=leases,
            gpu_processes=gpu_processes,
            heavy_processes=[describe(pid) for pid in heavy],
            ollama_models=ollama_loaded(self.ollama_root),
            stale_leases=stale,
        )


def lease_fields(lease: Lease) -> dict:
    return {
        "owner": lease.owner,
        "source": lease.source,
        "command": lease.command,
        "job": lease.job,
        "vram_mib": lease.vram_mib,
        "started_at": lease.started_at,
        "container": lease.container,
        "pid": lease.pid,
    }


def match_lease(
    pid: int, container: str, leases: List[LeaseInfo], processes: Dict[int, ProcInfo]
) -> Optional[LeaseInfo]:
    """The lease covering a process: same container, or a host lease whose writer
    is one of the process's ancestors (container PIDs are not host PIDs)."""
    if container:
        return next((lease for lease in leases if lease.container == container), None)
    chain = set(ancestors(pid, processes))
    return next(
        (lease for lease in leases if not lease.container and lease.pid in chain), None
    )


def read_host(cpu: CpuMeter) -> Host:
    memory = meminfo()
    load1 = float(Path("/proc/loadavg").read_text().split()[0])
    return Host(
        cpu_percent=round(cpu.host_percent(), 1),
        cpus=os.cpu_count() or 1,
        load1=load1,
        ram_total_mib=memory["MemTotal"],
        ram_used_mib=memory["MemTotal"] - memory["MemAvailable"],
        swap_total_mib=memory.get("SwapTotal", 0),
        swap_used_mib=memory.get("SwapTotal", 0) - memory.get("SwapFree", 0),
    )

from pathlib import Path

import pytest

from ezra.gpu.gpu_lease import Lease
from ezra.labstatus import collector
from ezra.labstatus.collector import OVER_LEASE_SLACK_MIB, Collector, Host, ProcInfo

GIB = 1024
CONTAINER = "c" * 64
USERS = {1000: "alice", 1001: "bob", 963: "ollama", 0: "root"}


class Machine:
    """A fake host: lease files, a process tree, and nvidia-smi's per-process memory."""

    def __init__(self):
        self.leases = []
        self.processes = {}
        self.gpu = {}
        self.containers = {}

    def lease(self, name, owner, vram_mib, pid, container="", live=True):
        lease = Lease(owner, "shell", "train", vram_mib, 0.0, pid, container=container)
        self.leases.append((Path(f"/run/gpu-leases/{name}.json"), lease, live))

    def process(self, pid, ppid, uid=1000, gpu_mib=None, container=""):
        self.processes[pid] = ProcInfo(pid, ppid, uid, ticks=0, rss_mib=100)
        if gpu_mib is not None:
            self.gpu[pid] = gpu_mib
        if container:
            self.containers[pid] = container

    def collect(self, monkeypatch):
        monkeypatch.setattr(collector, "read_leases", lambda: self.leases)
        monkeypatch.setattr(collector, "scan_processes", lambda: self.processes)
        monkeypatch.setattr(collector, "gpu_process_memory", lambda: self.gpu)
        monkeypatch.setattr(collector, "command_line", lambda pid: f"cmd {pid}")
        monkeypatch.setattr(
            collector, "container_of", lambda pid: self.containers.get(pid, "")
        )
        monkeypatch.setattr(collector, "user_name", lambda uid: USERS[uid])
        monkeypatch.setattr(collector, "read_gpu", lambda: None)
        monkeypatch.setattr(
            collector, "read_host", lambda cpu: Host(0, 1, 0, 1, 0, 0, 0)
        )
        monkeypatch.setattr(collector, "ollama_loaded", lambda root: {})
        return Collector("http://ollama").collect()


@pytest.fixture
def machine():
    return Machine()


def by_pid(snapshot):
    return {p.pid: p for p in snapshot.gpu_processes}


def test_host_lease_covers_descendants_of_its_writer(machine, monkeypatch):
    # gpu-lease (100) -> uv (200) -> python (300)
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.process(100, 1)
    machine.process(200, 100)
    machine.process(300, 200, gpu_mib=6 * GIB)

    snapshot = machine.collect(monkeypatch)

    process = by_pid(snapshot)[300]
    assert process.kind == "registered"
    assert process.lease_owner == "alice"
    assert process.reserved_mib == 8 * GIB
    assert snapshot.leases[0].gpu_mib == 6 * GIB
    assert not snapshot.leases[0].over


def test_lease_sums_its_processes_and_flags_overuse(machine, monkeypatch):
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.process(100, 1)
    machine.process(301, 100, gpu_mib=5 * GIB)
    machine.process(302, 100, gpu_mib=5 * GIB)

    lease = machine.collect(monkeypatch).leases[0]

    assert lease.gpu_mib == 10 * GIB
    assert lease.over


@pytest.mark.parametrize(
    "extra, over", [(OVER_LEASE_SLACK_MIB, False), (OVER_LEASE_SLACK_MIB + 1, True)]
)
def test_overuse_allows_slack_for_the_cuda_context(machine, monkeypatch, extra, over):
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.process(100, 1)
    machine.process(300, 100, gpu_mib=8 * GIB + extra)

    assert machine.collect(monkeypatch).leases[0].over is over


def test_container_lease_matches_by_container_not_pid(machine, monkeypatch):
    # The writer's PID (12) is in the container's namespace, not an ancestor here.
    machine.lease("job", "bob", 4 * GIB, pid=12, container=CONTAINER)
    machine.process(500, 1, uid=0)
    machine.process(501, 500, uid=0, gpu_mib=6 * GIB, container=CONTAINER)

    snapshot = machine.collect(monkeypatch)

    process = by_pid(snapshot)[501]
    assert process.kind == "registered"
    assert process.lease_owner == "bob"
    assert snapshot.leases[0].gpu_mib == 6 * GIB
    assert snapshot.leases[0].over


def test_container_process_does_not_match_a_host_lease(machine, monkeypatch):
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.process(100, 1)
    # Same PID chain as the host lease, but inside some other container.
    machine.process(300, 100, gpu_mib=2 * GIB, container=CONTAINER)

    snapshot = machine.collect(monkeypatch)

    assert by_pid(snapshot)[300].kind == "unknown"
    assert snapshot.leases[0].gpu_mib == 0


def test_processes_without_a_lease(machine, monkeypatch):
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.process(100, 1)
    # bob's process is not under alice's writer; Ollama runs as its own user.
    machine.process(400, 1, uid=1001, gpu_mib=3 * GIB)
    machine.process(600, 1, uid=963, gpu_mib=5 * GIB)

    snapshot = machine.collect(monkeypatch)

    processes = by_pid(snapshot)
    assert processes[400].kind == "unknown"
    assert processes[400].reserved_mib is None
    assert processes[600].kind == "ollama"
    assert snapshot.leases[0].gpu_mib == 0
    assert not snapshot.leases[0].over


def test_stale_leases_are_counted_not_listed(machine, monkeypatch):
    machine.lease("alice", "alice", 8 * GIB, pid=100)
    machine.lease("old", "bob", 4 * GIB, pid=200, live=False)
    machine.process(100, 1)

    snapshot = machine.collect(monkeypatch)

    assert [lease.owner for lease in snapshot.leases] == ["alice"]
    assert snapshot.stale_leases == 1
    assert snapshot.reserved_mib == 8 * GIB

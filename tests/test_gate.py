import time

import pytest

from ezra.gpu import gate
from ezra.gpu.gate import RESERVATION_WARN_SECONDS, GpuGate, Snapshot
from ezra.gpu.gpu_lease import GpuMemory, Lease

GIB = 1024
MODEL = "ezra"


def booking(id, name, vram_gib, start_in, hours=2):
    now = time.time()
    return {
        "id": id,
        "name": name,
        "note": "",
        "vram_mib": vram_gib * GIB,
        "start": now + start_in,
        "end": now + start_in + hours * 3600,
    }


def lease(owner, vram_gib):
    return Lease(owner, "shell", "train", vram_gib * GIB, 0.0, 1)


@pytest.fixture
def lab(monkeypatch):
    """A 32 GiB GPU; Ezra's model needs 10 GiB. Fill in leases and bookings."""
    state = {"leases": [], "bookings": []}
    monkeypatch.setenv("EZRA_MODEL_VRAM_MIB", "10G")
    monkeypatch.setattr(
        gate,
        "take_snapshot",
        lambda root: Snapshot(GpuMemory(32 * GIB, 0), state["leases"], {}),
    )
    monkeypatch.setattr(gate, "reservations", lambda: state["bookings"])
    return state


def notice(gpu_gate):
    return gpu_gate.reservation_notice(MODEL, "EZRA_MODEL_VRAM_MIB")


def test_no_bookings(lab):
    assert notice(GpuGate("http://ollama")) is None


def test_booking_soon_that_leaves_no_room(lab):
    lab["bookings"] = [booking(1, "alice", 24, start_in=300)]

    message = notice(GpuGate("http://ollama", "http://lab/status"))

    assert "alice (24 GiB" in message
    assert "http://lab/status" in message


def test_booking_soon_that_leaves_room(lab):
    lab["bookings"] = [booking(1, "alice", 16, start_in=300)]

    assert notice(GpuGate("http://ollama")) is None


def test_booking_after_the_warning_window(lab):
    lab["bookings"] = [booking(1, "alice", 24, start_in=RESERVATION_WARN_SECONDS + 60)]

    assert notice(GpuGate("http://ollama")) is None


def test_current_leases_count_too(lab):
    lab["leases"] = [lease("bob", 10)]
    lab["bookings"] = [booking(1, "alice", 16, start_in=300)]

    assert notice(GpuGate("http://ollama")) is not None


def test_bookings_add_up(lab):
    lab["bookings"] = [
        booking(1, "alice", 12, start_in=300),
        booking(2, "bob", 12, start_in=600),
    ]

    message = notice(GpuGate("http://ollama"))

    assert "alice" in message and "bob" in message


def test_started_booking_whose_owner_holds_a_lease_is_not_counted_twice(lab):
    lab["leases"] = [lease("Alice", 20)]
    lab["bookings"] = [booking(1, "alice", 20, start_in=-600)]

    assert notice(GpuGate("http://ollama")) is None


def test_started_booking_without_a_lease_yet(lab):
    lab["bookings"] = [booking(1, "alice", 24, start_in=-600)]

    assert notice(GpuGate("http://ollama")) is not None


def test_each_booking_is_announced_once(lab):
    gpu_gate = GpuGate("http://ollama")
    lab["bookings"] = [booking(1, "alice", 24, start_in=300)]
    assert notice(gpu_gate) is not None
    assert notice(gpu_gate) is None

    lab["bookings"].append(booking(2, "bob", 4, start_in=900))
    message = notice(gpu_gate)

    assert "bob" in message and "alice" not in message


def test_unknown_model_size_assumes_the_whole_gpu(lab, monkeypatch):
    monkeypatch.delenv("EZRA_MODEL_VRAM_MIB")
    monkeypatch.setattr(gate, "model_size_mib", lambda root, model: None)
    lab["bookings"] = [booking(1, "alice", 1, start_in=300)]

    assert notice(GpuGate("http://ollama")) is not None


def test_no_gpu(monkeypatch):
    monkeypatch.setattr(gate, "take_snapshot", lambda root: None)

    assert notice(GpuGate("http://ollama")) is None

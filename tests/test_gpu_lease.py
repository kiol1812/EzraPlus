import pytest

from ezra.gpu import gpu_lease
from ezra.gpu.gpu_lease import EXIT_BUSY, GpuMemory


@pytest.fixture
def no_space(monkeypatch, tmp_path):
    """A lease that is admitted, but the memory never frees up."""
    monkeypatch.setattr(gpu_lease, "gpu_memory", lambda: GpuMemory(32768, 30000))
    monkeypatch.setattr(
        gpu_lease, "acquire", lambda need, command, memory: (tmp_path / "x.json", -1)
    )
    monkeypatch.setattr(gpu_lease, "release", lambda path, fd: None)
    monkeypatch.setattr(gpu_lease, "reservations", lambda owner: [])
    monkeypatch.setattr(gpu_lease, "wait_for_space", lambda need, timeout: False)


def test_busy_while_ollama_still_holds_a_model(no_space, monkeypatch, capsys):
    monkeypatch.setattr(gpu_lease, "ollama_loaded", lambda root: {"ezra:latest": 20000})

    code = gpu_lease.run("20G", 5, ["true"])

    assert code == EXIT_BUSY
    error = capsys.readouterr().err
    assert "Ollama still has ezra:latest loaded" in error
    assert "without a lease" not in error


def test_busy_with_something_unregistered(no_space, monkeypatch, capsys):
    monkeypatch.setattr(gpu_lease, "ollama_loaded", lambda root: {})

    code = gpu_lease.run("20G", 5, ["true"])

    assert code == EXIT_BUSY
    assert "something without a lease" in capsys.readouterr().err

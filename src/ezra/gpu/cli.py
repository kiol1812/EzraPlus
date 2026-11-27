import argparse
import os
import shlex
import signal
import subprocess
import sys

from ezra.llm import LLMConfig

from . import ollama
from .gate import take_snapshot
from .leases import lease_dir, parse_size, remove_lease, write_lease

# EX_TEMPFAIL: the GPU is busy now, try again later.
EXIT_BUSY = 75


def status(root: str) -> int:
    snapshot = take_snapshot(root)
    if snapshot is None:
        print("nvidia-smi is not available.")
        return 1
    memory = snapshot.memory
    print(
        f"GPU       {memory.used_mib / 1024:.1f} / {memory.total_mib / 1024:.1f} GiB used"
    )
    print(f"Leases    ({lease_dir()})")
    for lease in snapshot.leases or []:
        print(f"  {lease.describe()}")
    if not snapshot.leases:
        print("  none")
    print("Ollama")
    for name, mib in snapshot.ollama_models.items():
        print(f"  {name}  {mib / 1024:.1f} GiB")
    if not snapshot.ollama_models:
        print("  no models loaded")
    print(f"Free for a new experiment  {snapshot.experiment_headroom() / 1024:.1f} GiB")
    print(f"Free for a new model       {snapshot.model_headroom() / 1024:.1f} GiB")
    return 0


def run(root: str, vram: str, command: list) -> int:
    if not command:
        print("ezra-gpu run: no command given", file=sys.stderr)
        return 2
    snapshot = take_snapshot(root)
    if snapshot is None:
        print("ezra-gpu: nvidia-smi is not available.", file=sys.stderr)
        return 1

    # Without --vram the experiment reserves the whole GPU.
    need = parse_size(vram) if vram else snapshot.memory.total_mib
    if need > snapshot.experiment_headroom():
        holders = "; ".join(x.describe() for x in snapshot.leases) or "other processes"
        print(
            f"ezra-gpu: {need / 1024:.1f} GiB requested but only "
            f"{max(snapshot.experiment_headroom(), 0) / 1024:.1f} GiB is free "
            f"(in use by {holders}).",
            file=sys.stderr,
        )
        return EXIT_BUSY

    try:
        lease_dir().mkdir(parents=True, exist_ok=True)
        lease = write_lease(need, shlex.join(command), os.getpid())
    except OSError as e:
        print(f"ezra-gpu: cannot write a lease in {lease_dir()}: {e}", file=sys.stderr)
        return 1

    try:
        # Unload Ollama models only when the experiment would not fit otherwise.
        if need > snapshot.memory.free_mib:
            for model in snapshot.ollama_models:
                if ollama.unload(root, model):
                    print(f"ezra-gpu: unloaded {model} from the GPU", file=sys.stderr)
        process = subprocess.Popen(command)
        # Forward SIGTERM (e.g. a cancelled Gitea Actions job) and keep the lease
        # until the child has actually exited.
        signal.signal(signal.SIGTERM, lambda *_: process.terminate())
        while True:
            try:
                code = process.wait()
                # Report death by signal as 128 + N, like a shell does.
                return 128 - code if code < 0 else code
            except KeyboardInterrupt:
                # The child got the same SIGINT; keep waiting so the lease outlives it.
                continue
    finally:
        remove_lease(lease)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ezra-gpu", description="Reserve GPU memory for an experiment."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status", help="Show GPU memory, leases and loaded models.")
    run_parser = sub.add_parser("run", help="Run a command under a GPU lease.")
    run_parser.add_argument(
        "--vram",
        help="GPU memory to reserve, e.g. 20G or 1500M. Default: the whole GPU.",
    )
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    root = ollama.api_root(LLMConfig.from_env().base_url)
    if args.action == "status":
        sys.exit(status(root))
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        sys.exit(run(root, args.vram, command))
    except ValueError as e:
        print(f"ezra-gpu: {e}", file=sys.stderr)
        sys.exit(2)

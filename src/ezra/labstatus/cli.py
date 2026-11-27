import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path

from ezra import labenv
from ezra.gpu.gpu_lease import ollama_root

from .collector import Collector
from .monitor import Monitor
from .server import serve
from .store import Store

DEFAULT_PORT = 8090


def default_db() -> Path:
    # systemd sets STATE_DIRECTORY from StateDirectory=; fall back for development.
    state = os.getenv("STATE_DIRECTORY")
    base = Path(state) if state else Path.home() / ".local" / "state" / "labstatus"
    return base / "history.db"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="lab-status", description="Lab machine resource monitor and status page."
    )
    sub = parser.add_subparsers(dest="action", required=True)
    serve_parser = sub.add_parser("serve", help="Run the monitor and the web page.")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, help="Default: STATUS_PORT or 8090.")
    serve_parser.add_argument(
        "--db", type=Path, default=None, help="SQLite history file."
    )
    serve_parser.add_argument(
        "--sample-seconds",
        type=float,
        default=30,
        help="How often to write history samples. Default 30.",
    )
    sub.add_parser("snapshot", help="Print one snapshot as JSON and exit.")
    args = parser.parse_args()

    lab = labenv.load()
    collector = Collector(
        ollama_root(os.getenv("EZRA_BASE_URL") or lab.get("EZRA_BASE_URL"))
    )

    if args.action == "snapshot":
        collector.collect()  # first pass sets the CPU baseline
        threading.Event().wait(1)
        json.dump(
            collector.collect().to_dict(), sys.stdout, ensure_ascii=False, indent=2
        )
        print()
        return

    store = Store(args.db or default_db())
    monitor = Monitor(collector, store, args.sample_seconds)
    links = {
        key.removesuffix("_URL").lower(): lab[key]
        for key in ("GITEA_URL", "WANDB_URL")
        if key in lab
    }
    port = args.port or int(lab.get("STATUS_PORT", DEFAULT_PORT))
    server = serve(monitor, args.host, port, links)

    def shutdown(*_) -> None:
        monitor.stop.set()
        threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=monitor.run, daemon=True).start()
    print(f"lab-status: serving on http://{args.host}:{port}", flush=True)
    server.serve_forever()

import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

from ezra import labenv
from ezra.gpu.gpu_lease import ollama_root

from . import announcements, motd, reservations, storage
from .collector import Collector
from .feedback import GiteaWorker
from .gitea import Gitea, GiteaError, read_token
from .monitor import Monitor
from .server import serve
from .store import Store

DEFAULT_PORT = 8090


SERVICE_DB = Path("/var/lib/labstatus/history.db")


def default_db() -> Path:
    # systemd sets STATE_DIRECTORY from StateDirectory=; an administrator running
    # `sudo -u labstatus lab-status ...` uses the service's database; fall back for
    # development.
    state = os.getenv("STATE_DIRECTORY")
    if state:
        return Path(state) / "history.db"
    if SERVICE_DB.exists():
        return SERVICE_DB
    return Path.home() / ".local" / "state" / "labstatus" / "history.db"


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
    sub.add_parser(
        "motd",
        help="Print the login message (announcements, GPU, reservations); "
        "at logins use the faster python -m ezra.labstatus.motd.",
    )
    announce = sub.add_parser(
        "announce",
        help="Add, list or remove announcements on the page (writes /etc/lab, needs root).",
    )
    announce.add_argument("text", nargs="?", help="Announcement text.")
    announce.add_argument(
        "--start", help='Show from this local time, "YYYY-MM-DD HH:MM".'
    )
    announce.add_argument(
        "--until", help='Hide after this local time, "YYYY-MM-DD HH:MM".'
    )
    announce.add_argument("--level", choices=announcements.LEVELS, default="info")
    announce.add_argument("--list", action="store_true", help="List announcements.")
    announce.add_argument("--remove", type=int, metavar="ID", help="Remove one.")
    announce.add_argument("--clear", action="store_true", help="Remove all.")
    booking = sub.add_parser(
        "reservations",
        help="List or remove GPU reservations (run as labstatus: sudo -u labstatus ...).",
    )
    booking.add_argument("--remove", type=int, metavar="ID", help="Remove one.")
    booking.add_argument("--db", type=Path, default=None, help="SQLite history file.")
    sub.add_parser(
        "gitea-check",
        help="Check the Gitea token, the Actions queue and the feedback repository.",
    )
    scan_parser = sub.add_parser(
        "storage-scan",
        help="Measure disk space per filesystem and per member (run as root by a timer).",
    )
    scan_parser.add_argument(
        "--file", type=Path, default=None, help="Output JSON file."
    )
    scan_parser.add_argument(
        "--du-seconds",
        type=float,
        default=storage.DU_SECONDS,
        help="Reuse members' usage measured within this many seconds. Default 3600.",
    )
    args = parser.parse_args()

    if args.action == "motd":
        sys.exit(motd.main())
    if args.action == "announce":
        sys.exit(manage_announcements(args))
    if args.action == "reservations":
        sys.exit(manage_reservations(args))
    if args.action == "storage-scan":
        result = storage.scan(args.file, args.du_seconds)
        print(
            f"{len(result['filesystems'])} filesystems, {len(result['members'])} members"
        )
        return

    lab = labenv.load()
    gitea_url = os.getenv("GITEA_URL") or lab.get("GITEA_URL")
    gitea = (
        Gitea(gitea_url, read_token(lab.get("LAB_GITEA_TOKEN_FILE")))
        if gitea_url
        else None
    )
    feedback_repo = os.getenv("LAB_FEEDBACK_REPO") or lab.get("LAB_FEEDBACK_REPO")

    if args.action == "gitea-check":
        sys.exit(gitea_check(gitea, feedback_repo))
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
    wandb_url = os.getenv("WANDB_URL") or lab.get("WANDB_URL")
    links = {
        name: url for name, url in (("gitea", gitea_url), ("wandb", wandb_url)) if url
    }
    docs_repo = os.getenv("LAB_DOCS_REPO") or lab.get("LAB_DOCS_REPO") or feedback_repo
    examples = os.getenv("LAB_EXAMPLE_REPOS") or lab.get("LAB_EXAMPLE_REPOS") or ""
    operations = os.getenv("LAB_OPS_LINKS") or lab.get("LAB_OPS_LINKS") or ""
    links["resources"] = resources(
        gitea_url, wandb_url, docs_repo, examples, operations
    )
    port = args.port or int(lab.get("STATUS_PORT", DEFAULT_PORT))
    worker = GiteaWorker(store, gitea, feedback_repo)
    server = serve(monitor, worker, args.host, port, links)

    def shutdown(*_) -> None:
        monitor.stop.set()
        worker.stop.set()
        worker.wake.set()
        threading.Thread(target=server.shutdown).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=monitor.run, daemon=True).start()
    threading.Thread(target=worker.run, daemon=True).start()
    print(f"lab-status: serving on http://{args.host}:{port}", flush=True)
    server.serve_forever()


def describe(path: str, repo: str) -> str:
    """ "owner/name · file" for a file view on Gitea or GitHub, else owner/name."""
    for marker in ("/src/branch/", "/blob/", "/tree/"):
        if marker in path:
            rest = path.split(marker, 1)[1].split("/", 1)
            return f"{repo} · {rest[1]}" if len(rest) > 1 else repo
    return repo


def stamp(timestamp: Optional[float]) -> str:
    return (
        "-"
        if timestamp is None
        else time.strftime("%Y-%m-%d %H:%M", time.localtime(timestamp))
    )


def manage_announcements(args) -> int:
    try:
        if args.list or not (args.text or args.remove or args.clear):
            items = announcements.load()
            if not items:
                print("No announcements.")
            for item in items:
                state = "shown" if announcements.active([item]) else "hidden"
                print(
                    f"#{item['id']} [{item['level']}, {state}] {stamp(item['start'])} to "
                    f"{stamp(item.get('end'))}: {item['text']}"
                )
            return 0
        if args.clear or args.remove:
            removed = announcements.remove(None if args.clear else args.remove)
            print(f"Removed {removed}.")
            return 0 if removed else 1
        start = announcements.parse_time(args.start) if args.start else None
        end = announcements.parse_time(args.until) if args.until else None
        item = announcements.add(args.text, start, end, args.level)
        print(f"Added #{item['id']}, shown until {stamp(item['end'])}.")
        return 0
    except PermissionError:
        print(f"Cannot write {announcements.announcements_file()}: run with sudo.")
        return 1
    except OSError as e:
        print(f"Cannot write {announcements.announcements_file()}: {e.strerror}.")
        return 1
    except ValueError as e:
        print(e)
        return 1


def manage_reservations(args) -> int:
    store = Store(args.db or default_db())
    if args.remove:
        row = store.reservation(args.remove)
        if row is None or not store.delete_reservation(args.remove):
            print(f"No reservation #{args.remove}.")
            return 1
        store.add_event("reservation", f"管理員刪除了 {row['name']} 的 GPU 預約")
        try:
            reservations.export(store.reservations())
        except OSError:
            pass
        print(f"Removed #{args.remove} ({row['name']}).")
        return 0
    rows = store.reservations()
    if not rows:
        print("No current or upcoming reservations.")
    for row in rows:
        note = f" ({row['note']})" if row["note"] else ""
        print(
            f"#{row['id']} {row['name']}: {row['vram_mib'] / 1024:.0f} GiB, "
            f"{stamp(row['start'])} to {stamp(row['end'])}{note}"
        )
    return 0


def parse_links(
    value: str, group: str, note: str, gitea_url: Optional[str]
) -> List[tuple]:
    """Comma-separated "[label=]target"; a target is a URL or a path on the lab's Gitea."""
    items = []
    for entry in filter(None, (part.strip() for part in value.split(","))):
        label, _, target = (
            entry.rpartition("=") if "=" in entry.split("/")[0] else ("", "", entry)
        )
        if target.startswith(("http://", "https://")):
            url = target
            path = target.split("://", 1)[1]
            # Without a label, name it owner/name, skipping the host.
            parts = path.rstrip("/").split("/")[1:3]
        elif gitea_url:
            url = f"{gitea_url}/{target.strip('/')}"
            path = target.strip("/")
            parts = path.split("/")[:2]
        else:
            continue
        name = "/".join(parts).removesuffix(".git") or path
        items.append(
            (group, label or name, url, describe(path, name) if label else note)
        )
    return items


def resources(
    gitea_url: Optional[str],
    wandb_url: Optional[str],
    docs_repo: Optional[str],
    examples: str,
    operations: str,
) -> List[dict]:
    """Links for the page, grouped; see LAB_EXAMPLE_REPOS and LAB_OPS_LINKS in lab.env."""
    items = [
        ("服務", "Gitea", gitea_url, "程式碼與 Gitea Actions"),
        ("服務", "W&B", wandb_url, "實驗紀錄與訓練曲線"),
        ("服務", "事件紀錄", "/events", "近一週與封存的事件"),
    ]
    if gitea_url and docs_repo:
        items += [
            ("文件與範例", "實驗室文件", f"{gitea_url}/{docs_repo}", docs_repo),
            (
                "文件與範例",
                "意見與回覆",
                f"{gitea_url}/{docs_repo}/issues",
                "意見箱開出的 issue",
            ),
        ]
    items += parse_links(examples, "文件與範例", "範例", gitea_url)
    if gitea_url:
        items += [
            (
                "維運",
                "Gitea 網站管理",
                f"{gitea_url}/-/admin",
                "帳號、Actions 變數（管理員）",
            ),
            (
                "維運",
                "Runner 狀態",
                f"{gitea_url}/-/admin/actions/runners",
                "Gitea Actions runner（管理員）",
            ),
        ]
    items += parse_links(operations, "維運", "維運", gitea_url)
    return [
        {"group": group, "label": label, "url": url, "note": note}
        for group, label, url, note in items
        if url
    ]


def gitea_check(gitea, repo) -> int:
    if gitea is None:
        print("GITEA_URL is not set (lab.env: LAB_HOST and GITEA_PORT).")
        return 1
    print(f"Gitea: {gitea.base_url}")
    if not gitea.token:
        print("No token: create /etc/lab/gitea-token (root:labstatus, mode 640).")
        return 1
    ok = True
    try:
        runs = gitea.active_runs()
        print(f"Actions queue: ok, {len(runs)} waiting or running")
        for run in runs:
            print(
                f"  {run.status:<12} {run.repo} #{run.number} {run.title} ({run.actor})"
            )
    except GiteaError as e:
        print(f"Actions queue: {e}")
        ok = False
    if not repo:
        print("Feedback: LAB_FEEDBACK_REPO is not set in lab.env.")
        return 1
    try:
        print(f"Feedback repository: ok, {gitea.check_repo(repo)}")
    except GiteaError as e:
        print(f"Feedback repository: {e}")
        ok = False
    return 0 if ok else 1

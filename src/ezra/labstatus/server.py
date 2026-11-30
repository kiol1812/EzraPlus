import json
import math
import secrets
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from . import announcements, reservations, storage
from .feedback import FeedbackError, GiteaWorker, RateLimit, validate
from .monitor import Monitor

HERE = Path(__file__).parent
PAGE = HERE / "page.html"
EVENTS_PAGE = HERE / "events.html"
STATIC = {
    "style.css": "text/css; charset=utf-8",
    "common.js": "text/javascript; charset=utf-8",
}


def page_version() -> str:
    """Changes whenever a page or a shared file changes, so open pages reload."""
    files = [PAGE, EVENTS_PAGE, *(HERE / name for name in STATIC)]
    return str(max(file.stat().st_mtime_ns for file in files))


MAX_BODY_BYTES = 32 * 1024
DEFAULT_GPU_MIB = 32 * 1024
UPCOMING_DAYS = 7


def when(start: float, end: float) -> str:
    layout = "%m/%d %H:%M"
    return f"{time.strftime(layout, time.localtime(start))}–{time.strftime(layout, time.localtime(end))}"


def number(query: Dict[str, list], key: str, default: float, limit: float) -> float:
    try:
        value = float(query.get(key, [default])[0])
    except ValueError:
        return default
    return min(max(value, 0), limit) if math.isfinite(value) else default


def make_handler(monitor: Monitor, worker: GiteaWorker, links: Dict[str, Any]):
    reservation_limit = RateLimit(limit=10)

    def gpu_total() -> int:
        snapshot = monitor.latest
        return snapshot.gpu.total_mib if snapshot and snapshot.gpu else DEFAULT_GPU_MIB

    def upcoming() -> list:
        horizon = time.time() + UPCOMING_DAYS * 86400
        return [
            reservations.public(r)
            for r in monitor.store.reservations()
            if r["start"] < horizon
        ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                # Read on each request, so an updated page needs no restart.
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/events":
                self.send(EVENTS_PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path.startswith("/static/") and url.path[8:] in STATIC:
                name = url.path[8:]
                self.send((HERE / name).read_bytes(), STATIC[name])
            elif url.path == "/api/status":
                snapshot = monitor.latest
                if snapshot is None:
                    self.json({"error": "collecting"}, HTTPStatus.SERVICE_UNAVAILABLE)
                else:
                    # Open pages reload themselves when this version changes.
                    version = page_version()
                    self.json(
                        {
                            **snapshot.to_dict(),
                            "links": links,
                            "page_version": version,
                            "actions": worker.queue.to_dict(),
                            "feedback_enabled": worker.feedback_enabled,
                            "announcements": announcements.active(announcements.load()),
                            "reservations": upcoming(),
                        }
                    )
            elif url.path == "/api/history":
                hours = number(query, "hours", 24, 24 * 30)
                self.json(monitor.store.history(hours))
            elif url.path == "/api/events":
                archived = query.get("archived", ["0"])[0] == "1"
                self.json(
                    {
                        "events": monitor.store.events(
                            limit=int(number(query, "limit", 100, 1000)),
                            offset=int(number(query, "offset", 0, 10**9)),
                            archived=archived,
                            kind=query.get("kind", [""])[0] or None,
                        ),
                        "counts": monitor.store.event_counts(archived),
                    }
                )
            elif url.path == "/api/reservations":
                rows = monitor.store.reservations()
                self.json(
                    {
                        "reservations": [reservations.public(r) for r in rows],
                        "total_mib": gpu_total(),
                    }
                )
            elif url.path == "/api/storage":
                self.json(storage.load() or {"error": "尚未量測"})
            elif url.path == "/api/usage":
                self.json(monitor.store.usage(number(query, "days", 7, 30)))
            else:
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def content_length(self) -> int:
            """Declared body size; ValueError unless it is a non-negative integer."""
            text = (self.headers.get("Content-Length") or "0").strip()
            if not (text.isascii() and text.isdigit()):
                raise ValueError("格式錯誤")
            return int(text)

        def body(self) -> object:
            length = self.content_length()
            if length > MAX_BODY_BYTES:
                raise ValueError("內容太長")
            return json.loads(self.rfile.read(length) or b"null")

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            prefix = "/api/reservations/"
            if not path.startswith(prefix) or not path[len(prefix) :].isdigit():
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            row = monitor.store.reservation(int(path[len(prefix) :]))
            try:
                token = str((self.body() or {}).get("token") or "")
            except (ValueError, AttributeError):
                token = ""
            if row is None:
                self.json({"error": "找不到這筆預約"}, HTTPStatus.NOT_FOUND)
                return
            if not token or not secrets.compare_digest(
                reservations.hash_token(token), row["token_hash"]
            ):
                self.json(
                    {"error": "只有建立預約的瀏覽器可以取消"}, HTTPStatus.FORBIDDEN
                )
                return
            monitor.store.delete_reservation(row["id"])
            monitor.store.add_event(
                "reservation",
                f"{row['name']} 取消了 GPU 預約（{when(row['start'], row['end'])}）",
            )
            monitor.export_reservations()
            self.json({"ok": True})

        def do_POST(self) -> None:
            if urlparse(self.path).path == "/api/reservations":
                self.create_reservation()
                return
            if urlparse(self.path).path != "/api/feedback":
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            if not worker.feedback_enabled:
                self.json({"error": "意見箱尚未設定"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            try:
                length = self.content_length()
            except ValueError:
                self.json({"error": "格式錯誤"}, HTTPStatus.BAD_REQUEST)
                return
            if length > MAX_BODY_BYTES:
                self.json({"error": "內容太長"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            try:
                fields = validate(json.loads(self.rfile.read(length) or b"null"))
            except (FeedbackError, ValueError) as e:
                message = str(e) if isinstance(e, FeedbackError) else "格式錯誤"
                self.json({"error": message}, HTTPStatus.BAD_REQUEST)
                return
            if not worker.limit.allow(self.client_address[0]):
                self.json(
                    {"error": "送出太頻繁，請稍後再試"}, HTTPStatus.TOO_MANY_REQUESTS
                )
                return
            self.json(worker.submit(fields))

        def create_reservation(self) -> None:
            total = gpu_total()
            try:
                item = reservations.validate(self.body(), total)
            except reservations.ReservationError as e:
                self.json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
                return
            except ValueError:
                self.json({"error": "格式錯誤"}, HTTPStatus.BAD_REQUEST)
                return
            clash = reservations.conflicts(item, monitor.store.reservations(), total)
            if clash:
                names = "、".join(
                    f"{r['name']}（{when(r['start'], r['end'])}，{r['vram_mib'] / 1024:.0f} GiB）"
                    for r in clash
                )
                self.json(
                    {
                        "error": f"和其他預約加總會超過 GPU 的 {total / 1024:.0f} GiB：{names}"
                    },
                    HTTPStatus.CONFLICT,
                )
                return
            if not reservation_limit.allow(self.client_address[0]):
                self.json(
                    {"error": "新增太頻繁，請稍後再試"}, HTTPStatus.TOO_MANY_REQUESTS
                )
                return
            token = reservations.new_token()
            reservation_id = monitor.store.add_reservation(
                item, reservations.hash_token(token)
            )
            monitor.store.add_event(
                "reservation",
                f"{item['name']} 預約 GPU {item['vram_mib'] / 1024:.0f} GiB"
                f"（{when(item['start'], item['end'])}）",
            )
            monitor.export_reservations()
            self.json({"id": reservation_id, "token": token})

        def json(self, data, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send(body, "application/json; charset=utf-8", status)

        def send(self, body: bytes, content_type: str, status=HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args) -> None:
            pass

    return Handler


def serve(
    monitor: Monitor, worker: GiteaWorker, host: str, port: int, links: Dict[str, Any]
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(monitor, worker, links))

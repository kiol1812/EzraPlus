import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from . import storage
from .feedback import FeedbackError, GiteaWorker, validate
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


def number(query: Dict[str, list], key: str, default: float, limit: float) -> float:
    try:
        return min(max(float(query.get(key, [default])[0]), 0), limit)
    except ValueError:
        return default


def make_handler(monitor: Monitor, worker: GiteaWorker, links: Dict[str, Any]):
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
            elif url.path == "/api/storage":
                self.json(storage.load() or {"error": "尚未量測"})
            elif url.path == "/api/usage":
                self.json(monitor.store.usage(number(query, "days", 7, 30)))
            else:
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/feedback":
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            if not worker.feedback_enabled:
                self.json({"error": "意見箱尚未設定"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            length = int(self.headers.get("Content-Length") or 0)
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

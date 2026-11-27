import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import parse_qs, urlparse

from .monitor import Monitor

PAGE = Path(__file__).with_name("page.html")


def number(query: Dict[str, list], key: str, default: float, limit: float) -> float:
    try:
        return min(max(float(query.get(key, [default])[0]), 0), limit)
    except ValueError:
        return default


def make_handler(monitor: Monitor, links: Dict[str, str]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                # Read on each request, so an updated page needs no restart.
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/status":
                snapshot = monitor.latest
                if snapshot is None:
                    self.json({"error": "collecting"}, HTTPStatus.SERVICE_UNAVAILABLE)
                else:
                    # Open pages reload themselves when this version changes.
                    version = str(PAGE.stat().st_mtime_ns)
                    self.json(
                        {**snapshot.to_dict(), "links": links, "page_version": version}
                    )
            elif url.path == "/api/history":
                hours = number(query, "hours", 24, 24 * 30)
                self.json(monitor.store.history(hours))
            elif url.path == "/api/events":
                self.json(monitor.store.events(int(number(query, "limit", 100, 1000))))
            elif url.path == "/api/usage":
                self.json(monitor.store.usage(number(query, "days", 7, 30)))
            else:
                self.send(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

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
    monitor: Monitor, host: str, port: int, links: Dict[str, str]
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(monitor, links))

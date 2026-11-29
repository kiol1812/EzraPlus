"""Feedback box and the background worker for everything that talks to Gitea."""

import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from .gitea import Gitea, GiteaError, Queue, fetch_queue
from .store import Store

CATEGORIES = ("建議", "問題回報", "文件錯誤", "其他")
MAX_TITLE = 100
MAX_BODY = 5000
MAX_NAME = 40
POLL_SECONDS = 30
# Per client address, to keep a stray script from flooding the issue tracker.
RATE_LIMIT = 5
RATE_WINDOW_SECONDS = 3600


class FeedbackError(ValueError):
    pass


def validate(data: object) -> Dict[str, str]:
    if not isinstance(data, dict):
        raise FeedbackError("格式錯誤")
    fields = {
        key: str(data.get(key) or "").strip()
        for key in ("category", "title", "body", "name")
    }
    if fields["category"] not in CATEGORIES:
        raise FeedbackError("請選擇類別")
    if not fields["title"] or len(fields["title"]) > MAX_TITLE:
        raise FeedbackError(f"標題必填，最多 {MAX_TITLE} 字")
    if not fields["body"] or len(fields["body"]) > MAX_BODY:
        raise FeedbackError(f"內容必填，最多 {MAX_BODY} 字")
    if len(fields["name"]) > MAX_NAME:
        raise FeedbackError(f"名字最多 {MAX_NAME} 字")
    return fields


def issue_text(item: dict) -> tuple:
    title = f"[{item['category']}] {item['title']}"
    body = (
        f"{item['body']}\n\n---\n"
        f"- 類別：{item['category']}\n"
        f"- 署名：{item['name'] or '匿名'}\n"
        f"- 來源：資源狀態頁面的意見箱（#{item['id']}）\n"
    )
    return title, body


class RateLimit:
    def __init__(self, limit: int = RATE_LIMIT, window: float = RATE_WINDOW_SECONDS):
        self.limit = limit
        self.window = window
        self.hits: Dict[str, Deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            hits = self.hits[key]
            while hits and hits[0] < now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True


class GiteaWorker:
    """Polls the Actions queue and delivers feedback as Gitea issues."""

    def __init__(self, store: Store, gitea: Optional[Gitea], repo: Optional[str]):
        self.store = store
        self.gitea = gitea
        self.repo = repo
        self.queue = Queue()
        self.limit = RateLimit()
        self.sending = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()

    @property
    def queue_enabled(self) -> bool:
        return bool(self.gitea and self.gitea.token)

    @property
    def feedback_enabled(self) -> bool:
        return self.queue_enabled and bool(self.repo)

    def run(self) -> None:
        while not self.stop.is_set():
            if self.queue_enabled:
                self.queue = fetch_queue(self.gitea)
            self.deliver()
            self.wake.wait(POLL_SECONDS)
            self.wake.clear()

    def submit(self, fields: Dict[str, str]) -> dict:
        """Store the feedback, then try to open the issue right away."""
        feedback_id = self.store.add_feedback(fields)
        self.store.add_event("feedback", f"意見箱收到一則「{fields['category']}」")
        url = self.send(feedback_id)
        return {"id": feedback_id, "url": url, "sent": bool(url)}

    def deliver(self) -> None:
        if not self.feedback_enabled:
            return
        for item in self.store.pending_feedback():
            if not self.send(item["id"]):
                break

    def send(self, feedback_id: int) -> str:
        if not self.feedback_enabled:
            return ""
        with self.sending:
            item = self.store.feedback(feedback_id)
            if item is None or item["issue_url"]:
                return item["issue_url"] if item else ""
            try:
                url = self.gitea.create_issue(self.repo, *issue_text(item))
            except GiteaError as e:
                self.store.mark_feedback(feedback_id, error=str(e))
                return ""
            self.store.mark_feedback(feedback_id, issue_url=url or "(created)")
            return url

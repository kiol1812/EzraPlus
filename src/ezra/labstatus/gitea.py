"""Gitea API client for the Actions queue and the feedback box (standard library only)."""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_TOKEN_FILE = "/etc/lab/gitea-token"
TIMEOUT_SECONDS = 10
# Gitea reports finished runs as "completed", with the result in "conclusion".
RUNNING = {"in_progress", "running"}
FINISHED = {"completed", "success", "failure", "cancelled", "skipped"}


class GiteaError(Exception):
    pass


def read_token(path: Optional[str] = None) -> Optional[str]:
    file = Path(path or os.getenv("LAB_GITEA_TOKEN_FILE") or DEFAULT_TOKEN_FILE)
    try:
        return file.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def timestamp(value: Any) -> Optional[float]:
    if not value or str(value).startswith("0001-"):
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


@dataclass
class Run:
    repo: str
    number: Optional[int]
    title: str
    workflow: str
    actor: str
    status: str
    created_at: Optional[float]
    started_at: Optional[float]
    url: str

    @classmethod
    def parse(cls, data: Dict[str, Any]) -> "Run":
        repo = data.get("repository") or {}
        actor = data.get("trigger_actor") or data.get("actor") or {}
        path = str(data.get("path") or "")
        return cls(
            repo=repo.get("full_name") or "",
            number=data.get("run_number"),
            title=data.get("display_title") or data.get("name") or "",
            workflow=path.split("@")[0].rsplit("/", 1)[-1],
            actor=actor.get("login") or "",
            status=str(data.get("status") or ""),
            created_at=timestamp(data.get("created_at")),
            started_at=timestamp(data.get("run_started_at") or data.get("started_at")),
            url=data.get("html_url") or "",
        )

    @property
    def running(self) -> bool:
        return self.status in RUNNING

    @property
    def finished(self) -> bool:
        return self.status in FINISHED


class Gitea:
    def __init__(self, base_url: str, token: Optional[str]):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def request(self, method: str, path: str, body: Optional[dict] = None) -> Any:
        if not self.token:
            raise GiteaError("沒有 Gitea token")
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            f"{self.base_url}/api/v1{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"token {self.token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return json.loads(response.read() or b"null")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:200]
            raise GiteaError(f"{method} {path}: HTTP {e.code} {detail}") from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise GiteaError(f"{method} {path}: {e}") from e

    def active_runs(self, limit: int = 50) -> List[Run]:
        """Runs that are waiting or running, oldest first (needs an admin token)."""
        data = self.request("GET", f"/admin/actions/runs?limit={limit}")
        items = data.get("workflow_runs", []) if isinstance(data, dict) else data or []
        runs = [Run.parse(item) for item in items]
        active = [run for run in runs if not run.finished]
        return sorted(active, key=lambda run: run.created_at or 0)

    def create_issue(self, repo: str, title: str, body: str) -> str:
        data = self.request(
            "POST", f"/repos/{repo}/issues", {"title": title, "body": body}
        )
        return data.get("html_url", "") if isinstance(data, dict) else ""

    def check_repo(self, repo: str) -> str:
        data = self.request("GET", f"/repos/{repo}")
        if not isinstance(data, dict):
            return repo
        # Forks start with issues turned off: the API still creates them, but
        # their pages answer 404 until the repository enables issues.
        if data.get("has_issues") is False:
            raise GiteaError(
                f"{repo} has issues turned off; enable them in the repository's "
                "Settings > Advanced Settings"
            )
        return data.get("full_name", repo)


@dataclass
class Queue:
    """The latest Actions queue as shown on the page."""

    time: Optional[float] = None
    runs: Optional[List[Run]] = None
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "runs": [asdict(run) | {"running": run.running} for run in self.runs or []],
            "error": self.error,
            "enabled": self.runs is not None or bool(self.error),
        }


def fetch_queue(gitea: Gitea) -> Queue:
    try:
        return Queue(time=time.time(), runs=gitea.active_runs())
    except GiteaError as e:
        return Queue(time=time.time(), error=str(e))

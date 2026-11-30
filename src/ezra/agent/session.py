import json
import os
import secrets
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional

from ezra.llm.client import Message

from .compact import is_summary

VERSION = 1
ROLES = {"user", "assistant", "tool"}
PREVIEW_CHARS = 60


class SessionError(Exception):
    pass


def new_id() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def valid_message(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("role") not in ROLES:
        return False
    if not isinstance(message.get("content"), (str, type(None))):
        return False
    if message["role"] == "tool":
        return isinstance(message.get("tool_call_id"), str)
    calls = message.get("tool_calls", [])
    return isinstance(calls, list) and all(
        isinstance(call, dict)
        and isinstance(call.get("id"), str)
        and isinstance(call.get("function"), dict)
        for call in calls
    )


@dataclass
class Session:
    """One conversation, saved under the state directory so it can be resumed."""

    directory: Path
    id: str = field(default_factory=new_id)
    cwd: str = field(default_factory=lambda: str(Path.cwd()))
    created: str = field(
        default_factory=lambda: datetime.now().isoformat("T", "seconds")
    )
    updated: str = ""
    messages: List[Message] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return self.directory / f"{self.id}.json"

    def preview(self) -> str:
        for message in self.messages:
            content = message.get("content") or ""
            if message["role"] == "user" and not is_summary(message):
                text = " ".join(content.split())
                if len(text) > PREVIEW_CHARS:
                    text = text[: PREVIEW_CHARS - 3] + "..."
                return text
        return "(empty)"

    def save(self, messages: List[Message]) -> None:
        """Write the conversation without its system prompt, replacing the file atomically."""
        self.messages = [m for m in messages if m["role"] != "system"]
        if not self.messages:
            return
        self.updated = datetime.now().isoformat("T", "seconds")
        data = {
            "version": VERSION,
            "id": self.id,
            "cwd": self.cwd,
            "created": self.created,
            "updated": self.updated,
            "messages": self.messages,
        }
        # Conversations hold file contents and command output, so keep them private.
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=self.directory, prefix=".session-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(temp, self.path)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, directory: Path, session_id: str) -> "Session":
        if not session_id or "/" in session_id or session_id.startswith("."):
            raise SessionError(f"Invalid session id: {session_id!r}")
        path = directory / f"{session_id}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SessionError(f"No session {session_id}.")
        except (OSError, ValueError) as e:
            raise SessionError(f"Cannot read session {session_id}: {e}")
        return cls.from_data(directory, data, session_id)

    @classmethod
    def from_data(cls, directory: Path, data: Any, session_id: str) -> "Session":
        if not isinstance(data, dict) or data.get("version") != VERSION:
            raise SessionError(f"Session {session_id} has an unknown format.")
        messages = data.get("messages")
        if not isinstance(messages, list) or not all(map(valid_message, messages)):
            raise SessionError(f"Session {session_id} has invalid messages.")
        return cls(
            directory,
            id=session_id,
            cwd=str(data.get("cwd", "")),
            created=str(data.get("created", "")),
            updated=str(data.get("updated", "")),
            messages=messages,
        )


def list_sessions(
    directory: Path, cwd: Optional[str] = None, limit: Optional[int] = None
) -> List[Session]:
    """Readable sessions, newest first, optionally only those started in cwd."""
    paths = []
    for path in directory.glob("*.json"):
        try:
            paths.append((path.stat().st_mtime, path))
        except OSError:
            continue
    sessions: List[Session] = []
    # Files are rewritten on every save, so mtime orders them without parsing each one.
    for _, path in sorted(paths, reverse=True):
        if limit is not None and len(sessions) >= limit:
            break
        try:
            session = Session.load(directory, path.stem)
        except SessionError:
            continue
        if cwd is None or session.cwd == cwd:
            sessions.append(session)
    return sessions


def summary_line(session: Session) -> str:
    turns = sum(
        1 for m in session.messages if m["role"] == "user" and not is_summary(m)
    )
    when = session.updated.replace("T", " ")
    return f"{session.id}  {when}  {turns:>3} turns  {session.preview()}"

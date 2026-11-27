from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Set

from .tools import Tool
from .tools.files import resolve


class Choice(Enum):
    ONCE = "once"
    ALWAYS = "always"
    DENY = "deny"


@dataclass(frozen=True)
class Approval:
    choice: Choice
    feedback: str = ""


def inside_cwd(path: str) -> bool:
    return resolve(path).is_relative_to(Path.cwd().resolve())


class Permissions:
    """Decides which tool calls run without asking. Rules last for the session."""

    def __init__(self):
        self.allow_edits = False
        self.allowed_commands: Set[str] = set()

    def is_allowed(self, tool: Tool, arguments: Dict[str, Any]) -> bool:
        if tool.kind == "read":
            return True
        if tool.kind == "edit":
            # Files outside the working directory always need confirmation.
            return self.allow_edits and inside_cwd(arguments.get("path", ""))
        if tool.kind == "shell":
            return arguments.get("command") in self.allowed_commands
        return False

    def allow_always(self, tool: Tool, arguments: Dict[str, Any]) -> None:
        if tool.kind == "edit":
            self.allow_edits = True
        elif tool.kind == "shell":
            self.allowed_commands.add(arguments.get("command", ""))

    @staticmethod
    def always_label(tool: Tool, arguments: Dict[str, Any]) -> str:
        if tool.kind == "edit":
            if not inside_cwd(arguments.get("path", "")):
                return ""
            return "allow all file edits in this directory for this session"
        if tool.kind == "shell":
            return "allow this exact command for this session"
        return ""

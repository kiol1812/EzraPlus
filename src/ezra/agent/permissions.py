from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .settings import Rule, Settings, inside, save_project_rules
from .tools import Tool


class Choice(Enum):
    ONCE = "once"
    SESSION = "session"
    PROJECT = "project"
    DENY = "deny"


class Decision(Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Approval:
    choice: Choice
    feedback: str = ""


class Permissions:
    """Decides whether a tool call runs, is blocked, or needs the user's approval."""

    def __init__(
        self, settings: Optional[Settings] = None, root: Optional[Path] = None
    ):
        self.settings = settings or Settings()
        self.root = (root or Path.cwd()).resolve()
        self.session: List[Rule] = []

    def check(
        self, tool: Tool, arguments: Dict[str, Any]
    ) -> Tuple[Decision, Optional[Rule]]:
        for rule in self.settings.deny:
            if rule.matches(tool.name, tool.kind, arguments, self.root, deny=True):
                return Decision.DENY, rule
        if tool.kind == "read":
            return Decision.ALLOW, None
        # Files outside the project always need confirmation.
        if tool.kind == "edit" and not inside(arguments.get("path"), self.root):
            return Decision.ASK, None
        for rule in self.settings.allow + self.session:
            if rule.matches(tool.name, tool.kind, arguments, self.root):
                return Decision.ALLOW, rule
        return Decision.ASK, None

    def suggested_rules(self, tool: Tool, arguments: Dict[str, Any]) -> List[Rule]:
        """Rules offered when the user chooses to stop being asked."""
        if tool.kind == "edit":
            if not inside(arguments.get("path"), self.root):
                return []
            return [Rule("edit_file"), Rule("write_file")]
        if tool.kind == "shell":
            return [Rule("run_shell", str(arguments.get("command", "")))]
        return []

    def remember(self, rules: List[Rule], choice: Choice) -> Optional[Path]:
        """Keep rules for the session, or also save them to the project settings."""
        if choice is Choice.PROJECT:
            self.settings.allow.extend(rules)
            return save_project_rules(
                self.root, rules, trust=not self.settings.untrusted
            )
        self.session.extend(rules)
        return None

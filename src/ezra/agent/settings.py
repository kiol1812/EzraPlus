import fnmatch
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tools import ToolKind
from .tools.files import resolve

RULE_PATTERN = re.compile(r"^(\w+)(?:\((.*)\))?$", re.DOTALL)
# Allow-prefix rules never match commands that chain, substitute or redirect.
SHELL_METACHARACTERS = re.compile(r"[;&|`$<>()\n]")
SEGMENT_SEPARATORS = re.compile(r"&&|\|\||[;|&\n]")


def user_settings_path() -> Path:
    base = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "ezra" / "settings.json"


def project_settings_path(root: Path) -> Path:
    return root / ".ezra" / "settings.json"


def project_root() -> Path:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        )
        return Path(result.stdout.strip()).resolve()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return Path.cwd().resolve()


def inside(path: Any, root: Path) -> bool:
    return isinstance(path, str) and resolve(path).is_relative_to(root)


def command_matches(spec: str, command: str, deny: bool) -> bool:
    command = command.strip()
    if deny:
        # Check every chained segment so "ls; rm -rf x" still hits "rm -rf:*".
        candidates = [part.strip() for part in SEGMENT_SEPARATORS.split(command)]
    elif spec.endswith(":*") and SHELL_METACHARACTERS.search(command):
        return False
    else:
        candidates = [command]

    if spec.endswith(":*"):
        prefix = spec[:-2].strip()
        return any(c == prefix or c.startswith(prefix + " ") for c in candidates)
    return spec in candidates


def path_matches(spec: str, path: Any, root: Path) -> bool:
    if not inside(path, root):
        return False
    relative = resolve(path).relative_to(root).as_posix()
    return any(fnmatch.fnmatch(relative, p) for p in {spec, spec.removeprefix("**/")})


@dataclass(frozen=True)
class Rule:
    tool: str
    spec: Optional[str] = None

    @classmethod
    def parse(cls, text: str) -> "Rule":
        match = RULE_PATTERN.match(text.strip())
        if not match:
            raise ValueError(f"invalid rule {text!r}")
        return cls(match.group(1), match.group(2))

    def __str__(self) -> str:
        return self.tool if self.spec is None else f"{self.tool}({self.spec})"

    def matches(
        self,
        tool: str,
        kind: ToolKind,
        arguments: Dict[str, Any],
        root: Path,
        deny: bool = False,
    ) -> bool:
        if self.tool != tool:
            return False
        if self.spec is None:
            return True
        if kind == "shell":
            return command_matches(self.spec, str(arguments.get("command", "")), deny)
        return path_matches(self.spec, arguments.get("path"), root)


@dataclass
class Settings:
    allow: List[Rule] = field(default_factory=list)
    deny: List[Rule] = field(default_factory=list)
    sources: List[Path] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def read_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top level must be a JSON object")
    return data


def load_settings(root: Path) -> Settings:
    settings = Settings()
    for path in (user_settings_path(), project_settings_path(root)):
        if not path.exists():
            continue
        try:
            permissions = read_json(path).get("permissions", {})
            allow = [Rule.parse(text) for text in permissions.get("allow", [])]
            deny = [Rule.parse(text) for text in permissions.get("deny", [])]
        except (OSError, ValueError, AttributeError, TypeError) as e:
            settings.errors.append(f"{path}: {e}")
            continue
        settings.allow.extend(allow)
        settings.deny.extend(deny)
        settings.sources.append(path)
    return settings


def save_project_rules(root: Path, rules: List[Rule]) -> Path:
    path = project_settings_path(root)
    data = read_json(path) if path.exists() else {}
    allow = data.setdefault("permissions", {}).setdefault("allow", [])
    for rule in rules:
        if str(rule) not in allow:
            allow.append(str(rule))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path

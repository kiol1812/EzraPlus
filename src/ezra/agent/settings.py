import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tools import ToolKind
from .tools.files import resolve

RULE_PATTERN = re.compile(r"^(\w+)(?:\((.*)\))?$", re.DOTALL)
# Allow-prefix rules never match commands that chain, substitute or redirect.
SHELL_METACHARACTERS = re.compile(r"[;&|`$<>()\n]")
# Deny rules also look inside $(...), backticks, subshells and { ...; } groups.
DENY_SEPARATORS = re.compile(r"&&|\|\||\$\(|[;|&\n`(){}]")
# Leading words that run the rest of the line as a command.
COMMAND_WRAPPERS = {"sudo", "doas", "env", "command", "exec", "nohup", "time", "nice"}
SHELLS = {"sh", "bash", "dash", "zsh", "fish"}
ASSIGNMENT = re.compile(r"^\w+=")


def config_dir() -> Path:
    return Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config")) / "ezra"


def user_settings_path() -> Path:
    return config_dir() / "settings.json"


def trust_path() -> Path:
    """Project settings files whose allow rules the user accepted, by content hash."""
    return config_dir() / "trusted.json"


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


def words(text: str) -> List[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def simple_commands(command: str, depth: int = 0) -> List[str]:
    """Every command a deny rule should see, normalised: chained, substituted and
    `bash -c` commands separately, without sudo/env/VAR= prefixes, the program
    without its directory, and single spaces between words.

    Best effort: it does not understand long options, aliases or scripts.
    """
    found = []
    for segment in DENY_SEPARATORS.split(command):
        tokens = words(segment)
        while tokens and (tokens[0] in COMMAND_WRAPPERS or ASSIGNMENT.match(tokens[0])):
            tokens = tokens[1:]
            while tokens and tokens[0].startswith("-"):
                tokens = tokens[1:]
        if not tokens:
            continue
        tokens[0] = tokens[0].rsplit("/", 1)[-1]
        if tokens[0] in SHELLS and "-c" in tokens[1:-1] and depth < 3:
            found += simple_commands(tokens[tokens.index("-c") + 1], depth + 1)
        found.append(" ".join(tokens))
    return found


def short_flags(tokens: List[str]) -> set:
    """Letters of short options, with clusters split: "-rf" and "-f -r" give {r, f}."""
    return {
        letter
        for token in tokens
        if token.startswith("-") and not token.startswith("--")
        for letter in token[1:]
    }


def flags_match(prefix: str, command: str) -> bool:
    """A deny prefix made of a program and short options ("rm -rf") matches that
    program given at least those options, in any order or grouping."""
    spec, tokens = prefix.split(), command.split()
    options = spec[1:]
    if not options or not all(o.startswith("-") and o[1:2] != "-" for o in options):
        return False
    return (
        bool(tokens)
        and tokens[0] == spec[0]
        and short_flags(options) <= short_flags(tokens[1:])
    )


def command_matches(spec: str, command: str, deny: bool) -> bool:
    command = command.strip()
    if deny:
        candidates = simple_commands(command)
        spec = " ".join(words(spec[:-2])) + ":*" if spec.endswith(":*") else spec
        spec = spec if spec.endswith(":*") else " ".join(words(spec))
    elif spec.endswith(":*") and SHELL_METACHARACTERS.search(command):
        return False
    else:
        candidates = [command]

    if spec.endswith(":*"):
        prefix = spec[:-2].strip()
        return any(
            c == prefix
            or c.startswith(prefix + " ")
            or (deny and flags_match(prefix, c))
            for c in candidates
        )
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
    # Allow rules from a project settings file the user has not trusted yet.
    untrusted: List[Rule] = field(default_factory=list)
    untrusted_source: Optional[Path] = None

    def trust_project(self) -> None:
        """Accept the project's allow rules now and in later sessions."""
        if self.untrusted_source is not None:
            remember_trust(self.untrusted_source)
        self.allow.extend(self.untrusted)
        self.untrusted, self.untrusted_source = [], None


def read_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top level must be a JSON object")
    return data


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trust() -> Dict[str, str]:
    try:
        data = read_json(trust_path())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)}


def is_trusted(path: Path) -> bool:
    return read_trust().get(str(path.resolve())) == fingerprint(path)


def remember_trust(path: Path) -> None:
    trust = read_trust()
    trust[str(path.resolve())] = fingerprint(path)
    trust_path().parent.mkdir(parents=True, exist_ok=True)
    trust_path().write_text(json.dumps(trust, indent=2) + "\n", encoding="utf-8")


def load_settings(root: Path) -> Settings:
    """User rules, plus the project's deny rules and, once the user trusts that
    exact file, its allow rules: a cloned repository must not approve commands."""
    settings = Settings()
    project = project_settings_path(root)
    for path in (user_settings_path(), project):
        if not path.exists():
            continue
        try:
            permissions = read_json(path).get("permissions", {})
            allow = [Rule.parse(text) for text in permissions.get("allow", [])]
            deny = [Rule.parse(text) for text in permissions.get("deny", [])]
            trusted = path != project or not allow or is_trusted(path)
        except (OSError, ValueError, AttributeError, TypeError) as e:
            settings.errors.append(f"{path}: {e}")
            continue
        if trusted:
            settings.allow.extend(allow)
        else:
            settings.untrusted, settings.untrusted_source = allow, path
        settings.deny.extend(deny)
        settings.sources.append(path)
    return settings


def save_project_rules(root: Path, rules: List[Rule], trust: bool = True) -> Path:
    """Add allow rules the user chose; trust the file unless it already held
    rules the user has not accepted."""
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
    if trust:
        remember_trust(path)
    return path

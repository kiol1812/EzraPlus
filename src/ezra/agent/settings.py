import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def program(token: str) -> str:
    return token.rsplit("/", 1)[-1]


def is_wrapper(token: str) -> bool:
    return program(token) in COMMAND_WRAPPERS or bool(ASSIGNMENT.match(token))


def shell_script(tokens: List[str]) -> Optional[str]:
    """The script of `bash -c '...'`, also with grouped flags such as -lc or -ec."""
    flags = False
    for token in tokens[1:]:
        if token.startswith("-") and not token.startswith("--"):
            flags = flags or "c" in token[1:]
        elif flags:
            return token
        else:
            return None
    return None


@lru_cache(maxsize=256)
def simple_commands(command: str, depth: int = 0) -> Tuple[str, ...]:
    """Every command a deny rule should see: each chained, substituted and
    `bash -c` command, as written (with single spaces) and with the program's
    directory removed. After sudo/env/VAR= and similar prefixes, every later word
    is also tried as the start of the command, since their options take values.

    Best effort: it does not understand long options, aliases or scripts.
    """
    found: List[str] = []
    for segment in DENY_SEPARATORS.split(command):
        tokens = words(segment)
        if not tokens:
            continue
        starts = range(len(tokens)) if is_wrapper(tokens[0]) else range(1)
        for start in starts:
            rest = tokens[start:]
            found.append(" ".join(rest))
            found.append(" ".join([program(rest[0]), *rest[1:]]))
            script = shell_script(rest) if program(rest[0]) in SHELLS else None
            if script and depth < 3:
                found += simple_commands(script, depth + 1)
    return tuple(dict.fromkeys(found))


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


def spec_forms(spec: str) -> Tuple[str, ...]:
    """A deny spec as written (with single spaces) and with its program's
    directory removed, to compare with the forms simple_commands produces."""
    tokens = words(spec)
    if not tokens:
        return (spec,)
    return tuple(
        dict.fromkeys([" ".join(tokens), " ".join([program(tokens[0]), *tokens[1:]])])
    )


def command_matches(spec: str, command: str, deny: bool) -> bool:
    command = command.strip()
    prefix_rule = spec.endswith(":*")
    if deny:
        candidates = simple_commands(command)
        specs = spec_forms(spec[:-2] if prefix_rule else spec)
    elif prefix_rule and SHELL_METACHARACTERS.search(command):
        return False
    else:
        candidates = (command,)
        specs = (spec[:-2].strip() if prefix_rule else spec,)

    if prefix_rule:
        return any(
            c == prefix
            or c.startswith(prefix + " ")
            or (deny and flags_match(prefix, c))
            for prefix in specs
            for c in candidates
        )
    return any(s in candidates for s in specs)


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
    # Hash of the project settings file as read, so trust covers what was shown.
    project_fingerprint: Optional[str] = None

    def trust_project(self) -> None:
        """Accept the project's allow rules now and in later sessions."""
        if self.untrusted_source is not None and self.project_fingerprint:
            remember_trust(self.untrusted_source, self.project_fingerprint)
        self.allow.extend(self.untrusted)
        self.untrusted, self.untrusted_source = [], None


def parse_json(raw: bytes) -> Dict[str, Any]:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top level must be a JSON object")
    return data


def read_json(path: Path) -> Dict[str, Any]:
    return parse_json(path.read_bytes())


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_trust() -> Dict[str, str]:
    try:
        data = read_json(trust_path())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)}


def remember_trust(path: Path, fingerprint: str) -> None:
    trust = read_trust()
    trust[str(path.resolve())] = fingerprint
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
            # Parse and hash the same bytes, so a later rewrite is not trusted.
            raw = path.read_bytes()
            permissions = parse_json(raw).get("permissions", {})
            allow = [Rule.parse(text) for text in permissions.get("allow", [])]
            deny = [Rule.parse(text) for text in permissions.get("deny", [])]
        except (OSError, ValueError, AttributeError, TypeError) as e:
            settings.errors.append(f"{path}: {e}")
            continue
        trusted = path != project or not allow
        if path == project:
            settings.project_fingerprint = digest(raw)
            trusted = trusted or (
                read_trust().get(str(path.resolve())) == settings.project_fingerprint
            )
        if trusted:
            settings.allow.extend(allow)
        else:
            settings.untrusted, settings.untrusted_source = allow, path
        settings.deny.extend(deny)
        settings.sources.append(path)
    return settings


def save_project_rules(root: Path, rules: List[Rule], settings: Settings) -> Path:
    """Add allow rules the user chose. The result is trusted only when the file is
    still what this session loaded and holds no rules the user has not accepted;
    otherwise the next session asks about the whole file."""
    path = project_settings_path(root)
    raw = path.read_bytes() if path.exists() else None
    unchanged = (None if raw is None else digest(raw)) == settings.project_fingerprint
    data = parse_json(raw) if raw is not None else {}
    allow = data.setdefault("permissions", {}).setdefault("allow", [])
    for rule in rules:
        if str(rule) not in allow:
            allow.append(str(rule))
    written = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(written)
    if unchanged and not settings.untrusted:
        settings.project_fingerprint = digest(written)
        remember_trust(path, settings.project_fingerprint)
    return path

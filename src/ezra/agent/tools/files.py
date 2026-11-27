import fnmatch
import os
import re
import subprocess
from pathlib import Path
from typing import Iterator, List, Optional

from .base import Tool, ToolError

SKIP_DIRS = {
    ".git",
    ".venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}
MAX_LIST_RESULTS = 500
MAX_GREP_MATCHES = 200
MAX_GREP_FILE_BYTES = 2_000_000
MAX_LINE_CHARS = 300


def resolve(path: str) -> Path:
    return (Path.cwd() / Path(path).expanduser()).resolve()


def display(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def is_binary(path: Path) -> bool:
    with open(path, "rb") as f:
        return b"\0" in f.read(8192)


def iter_files(root: Path) -> Iterator[Path]:
    """Yield files under root, honouring .gitignore when root is inside a git repo."""
    try:
        result = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
            capture_output=True,
            check=True,
        )
        for name in sorted(set(result.stdout.decode().split("\0"))):
            path = root / name
            if name and path.is_file():
                yield path
        return
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(dirpath) / name


def require_dir(path: str) -> Path:
    root = resolve(path)
    if not root.is_dir():
        raise ToolError(f"Not a directory: {path}")
    return root


def read_file(path: str, offset: int = 1, limit: int = 2000) -> str:
    target = resolve(path)
    if not target.exists():
        raise ToolError(f"File not found: {path}")
    if target.is_dir():
        raise ToolError(f"{path} is a directory; use list_files instead.")
    if is_binary(target):
        raise ToolError(f"{path} is a binary file.")

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(offset, 1)
    selected = lines[start - 1 : start - 1 + limit]
    if not selected:
        return f"(no lines from {start}; the file has {len(lines)} lines)"

    width = len(str(start + len(selected) - 1))
    body = "\n".join(
        f"{number:>{width}}\t{line}" for number, line in enumerate(selected, start)
    )
    remaining = len(lines) - (start - 1 + len(selected))
    if remaining > 0:
        body += f"\n... [{remaining} more lines; continue with offset={start + len(selected)}]"
    return body


def list_files(pattern: str = "*", path: str = ".") -> str:
    root = require_dir(path)
    # fnmatch's "*" already crosses "/"; strip a leading "**/" so top-level files match too.
    patterns = {pattern, pattern.removeprefix("**/")}

    matches: List[str] = []
    for file in iter_files(root):
        relative = file.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(relative, p) for p in patterns):
            matches.append(display(file))
            if len(matches) >= MAX_LIST_RESULTS:
                matches.append(f"... [stopped at {MAX_LIST_RESULTS} results]")
                break
    return "\n".join(matches) if matches else "No files matched."


def grep(pattern: str, path: str = ".", glob: Optional[str] = None) -> str:
    try:
        regex = re.compile(pattern)
    except re.error as e:
        raise ToolError(f"Invalid regular expression: {e}")

    target = resolve(path)
    if target.is_file():
        files: Iterator[Path] = iter([target])
        root = target.parent
    else:
        root = require_dir(path)
        files = iter_files(root)

    results: List[str] = []
    for file in files:
        relative = file.relative_to(root).as_posix()
        if glob and not fnmatch.fnmatch(relative, glob):
            continue
        try:
            if file.stat().st_size > MAX_GREP_FILE_BYTES or is_binary(file):
                continue
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                results.append(f"{display(file)}:{number}: {line[:MAX_LINE_CHARS]}")
                if len(results) >= MAX_GREP_MATCHES:
                    results.append(f"... [stopped at {MAX_GREP_MATCHES} matches]")
                    return "\n".join(results)
    return "\n".join(results) if results else "No matches."


READ_FILE = Tool(
    name="read_file",
    description=(
        "Read a text file. Returns lines prefixed with their line numbers. "
        "Use offset and limit to page through long files."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path, relative to the working directory or absolute.",
            },
            "offset": {
                "type": "integer",
                "description": "1-based line number to start from. Default 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of lines to return. Default 2000.",
            },
        },
        "required": ["path"],
    },
    func=read_file,
)

LIST_FILES = Tool(
    name="list_files",
    description=(
        "List files whose path (relative to `path`) matches a glob pattern, "
        "e.g. '*.py' or 'src/*/test_*.py'. Respects .gitignore inside git repositories."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern. Default '*' (all files).",
            },
            "path": {
                "type": "string",
                "description": "Directory to search. Default: the working directory.",
            },
        },
    },
    func=list_files,
)

GREP = Tool(
    name="grep",
    description=(
        "Search file contents with a Python regular expression. "
        "Returns matching lines as 'path:line: text'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {
                "type": "string",
                "description": "File or directory to search. Default: the working directory.",
            },
            "glob": {
                "type": "string",
                "description": "Only search files whose relative path matches this glob, e.g. '*.py'.",
            },
        },
        "required": ["pattern"],
    },
    func=grep,
)

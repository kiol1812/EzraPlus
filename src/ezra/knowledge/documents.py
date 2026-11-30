import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from ezra import labenv

SUFFIXES = {".typ", ".md"}
# Templates have no headings: each file is one section, titled by its folder and name.
TEMPLATE_SUFFIXES = {".yaml", ".yml", ".py", ".toml"}
TEMPLATE_NAMES = {"Dockerfile"}
MAX_CHUNK_CHARS = 1200
HEADINGS = {
    ".typ": re.compile(r"^(=+)\s+(.+)$"),
    ".md": re.compile(r"^(#+)\s+(.+)$"),
}
# Typst page setup and helper definitions carry no content worth indexing.
TYPST_DIRECTIVE = re.compile(r"^\s*#(import|let|set|show|pagebreak|h|v)\b")
SECRET = re.compile(
    r"(密碼|口令|password|passwd|pwd|token|secret|api[ _-]?key)"
    # A value starting with $ is a reference such as ${{ secrets.X }}, not a secret.
    r"(\s*[:：=]\s*)([*`'\"]*)(?!\$)([^\s*`'\"，,。；;]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str


def knowledge_paths() -> List[Path]:
    value = os.getenv("EZRA_KNOWLEDGE_PATHS", "")
    return [Path(p).expanduser().resolve() for p in value.split(os.pathsep) if p]


def is_template(path: Path) -> bool:
    return path.suffix in TEMPLATE_SUFFIXES or path.name in TEMPLATE_NAMES


def is_document(path: Path) -> bool:
    return path.suffix in SUFFIXES or is_template(path)


def iter_documents(paths: List[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_file() and is_document(path):
            yield path
        elif path.is_dir():
            for file in sorted(path.rglob("*")):
                hidden = any(
                    part.startswith(".") for part in file.relative_to(path).parts
                )
                if file.is_file() and is_document(file) and not hidden:
                    yield file


def redact(text: str) -> str:
    """Replace values that follow password-like keywords, e.g. "密碼：xxx"."""
    return SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED]", text)


def parse_sections(path: Path, text: str) -> List[Tuple[List[str], str]]:
    """Split a document into (heading path, body) pairs."""
    if is_template(path):
        return [([], text.strip())]
    heading = HEADINGS[path.suffix]
    typst = path.suffix == ".typ"
    sections: List[Tuple[List[str], List[str]]] = []
    stack: List[str] = []
    # Typst preamble before the first heading is template setup; Markdown keeps it.
    body: Optional[List[str]] = None if typst else []
    in_fence = False

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else heading.match(line)
        if match:
            if body is not None:
                sections.append((list(stack), body))
            level = len(match.group(1))
            stack = stack[: level - 1] + [match.group(2).strip()]
            body = []
            continue
        if body is None or (typst and not in_fence and TYPST_DIRECTIVE.match(line)):
            continue
        body.append(line)

    if body is not None:
        sections.append((list(stack), body))
    return [(titles, "\n".join(lines).strip()) for titles, lines in sections]


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> List[str]:
    pieces: List[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        if len(paragraph) > limit and current:
            # Keep the text before an oversized paragraph ahead of its slices.
            pieces.append(current)
            current = ""
        while len(paragraph) > limit:
            pieces.append(paragraph[:limit])
            paragraph = paragraph[limit:]
        if current and len(current) + len(paragraph) + 2 > limit:
            pieces.append(current)
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}" if current else paragraph
    if current:
        pieces.append(current)
    return pieces


def load_chunks(
    paths: List[Path], variables: Optional[Dict[str, str]] = None
) -> List[Chunk]:
    """Chunks of every document, with ${VAR} replaced from lab.env, then redacted."""
    chunks: List[Chunk] = []
    for path in iter_documents(paths):
        text = path.read_text(encoding="utf-8", errors="replace")
        text = redact(labenv.substitute(text, variables or {}))
        sections = parse_sections(path, text)
        # Typst files without headings are templates, packages or slides.
        if path.suffix == ".typ" and not any(titles for titles, _ in sections):
            continue
        for titles, body in sections:
            if not body:
                continue
            name = f"{path.parent.name}/{path.name}" if is_template(path) else path.name
            title = " > ".join([name, *titles])
            pieces = split_text(body)
            for i, piece in enumerate(pieces, 1):
                suffix = f" ({i}/{len(pieces)})" if len(pieces) > 1 else ""
                chunks.append(
                    Chunk(
                        id=f"{title}{suffix}",
                        source=str(path),
                        title=title,
                        text=piece,
                    )
                )
    return chunks

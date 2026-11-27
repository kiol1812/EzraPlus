import difflib
from pathlib import Path
from typing import Tuple

from .base import Tool, ToolError
from .files import display, resolve

MAX_PREVIEW_LINES = 200


def read_text(path: Path) -> str:
    # newline="" keeps CRLF line endings intact on write-back.
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except UnicodeDecodeError:
        raise ToolError(f"{display(path)} is not a UTF-8 text file.")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def unified_diff(path: Path, before: str, after: str, new: bool = False) -> str:
    label = display(path)
    lines = difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile="/dev/null" if new else f"a/{label}",
        tofile=f"b/{label}",
        lineterm="",
    )
    return "\n".join(lines) or "(no changes)"


def clip(text: str) -> str:
    lines = text.splitlines()
    if len(lines) <= MAX_PREVIEW_LINES:
        return text
    hidden = len(lines) - MAX_PREVIEW_LINES
    return "\n".join(lines[:MAX_PREVIEW_LINES] + [f"... ({hidden} more lines)"])


def apply_edit(
    path: str, old_string: str, new_string: str, replace_all: bool
) -> Tuple[Path, str, str, int]:
    target = resolve(path)
    if not target.is_file():
        raise ToolError(f"File not found: {path}. Use write_file to create a new file.")
    if not old_string:
        raise ToolError("old_string must not be empty.")
    if old_string == new_string:
        raise ToolError("old_string and new_string are identical.")

    original = read_text(target)
    count = original.count(old_string)
    if count == 0:
        raise ToolError(
            "old_string was not found. Read the file again and copy the text exactly, "
            "including whitespace and indentation."
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_string appears {count} times. Include more surrounding lines to make "
            "it unique, or set replace_all to true."
        )

    updated = original.replace(old_string, new_string, -1 if replace_all else 1)
    return target, original, updated, count if replace_all else 1


def edit_file(
    path: str, old_string: str, new_string: str, replace_all: bool = False
) -> str:
    target, _, updated, replaced = apply_edit(path, old_string, new_string, replace_all)
    write_text(target, updated)
    return f"Edited {display(target)} ({replaced} replacement{'s' if replaced > 1 else ''})."


def preview_edit(
    path: str, old_string: str, new_string: str, replace_all: bool = False
) -> str:
    target, original, updated, _ = apply_edit(path, old_string, new_string, replace_all)
    return clip(unified_diff(target, original, updated))


def write_file(path: str, content: str) -> str:
    target = resolve(path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory.")
    existed = target.exists()
    write_text(target, content)
    action = "Overwrote" if existed else "Created"
    return f"{action} {display(target)} ({len(content.splitlines())} lines)."


def preview_write(path: str, content: str) -> str:
    target = resolve(path)
    if target.is_dir():
        raise ToolError(f"{path} is a directory.")
    if target.exists():
        return clip(unified_diff(target, read_text(target), content))
    return clip(unified_diff(target, "", content, new=True))


EDIT_FILE = Tool(
    name="edit_file",
    description=(
        "Replace an exact string in an existing file. Read the file first and copy "
        "old_string exactly, including indentation. old_string must be unique in the "
        "file unless replace_all is true."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to edit."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence. Default false.",
            },
        },
        "required": ["path", "old_string", "new_string"],
    },
    func=edit_file,
    kind="edit",
    preview=preview_edit,
)

WRITE_FILE = Tool(
    name="write_file",
    description=(
        "Create a new file, or overwrite an existing one with the full new content. "
        "Prefer edit_file for changes to existing files."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to write."},
            "content": {"type": "string", "description": "Complete file content."},
        },
        "required": ["path", "content"],
    },
    func=write_file,
    kind="edit",
    preview=preview_write,
)

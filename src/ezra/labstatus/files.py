"""Writing files that other accounts can see into, without trusting the directory."""

import contextlib
import os
import tempfile
from pathlib import Path


def write_public(path: Path, text: str) -> None:
    """Atomically replace path with a world-readable file holding text.

    The temporary file gets a random name and is created exclusively, so another
    account with write access to the directory cannot plant a symlink or a file of
    its own there and have this process write or chmod through it.
    """
    fd, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".new"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(text)
            os.fchmod(file.fileno(), 0o644)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise

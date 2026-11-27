"""Lab-wide settings from /etc/lab/lab.env, the single source for addresses and ports.

The file uses KEY=value lines, which both `source` in bash and systemd's
EnvironmentFile= accept, so values are taken literally (no ${...} expansion).
"""

import hashlib
import os
import re
from pathlib import Path
from typing import Dict, Optional

DEFAULT_PATH = "/etc/lab/lab.env"
LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# Derived URLs, filled in from LAB_HOST and a port unless the file sets them.
URLS = {
    "GITEA_URL": "GITEA_PORT",
    "WANDB_URL": "WANDB_PORT",
    "STATUS_URL": "STATUS_PORT",
}


def lab_env_path() -> Path:
    return Path(os.getenv("LAB_ENV_FILE", DEFAULT_PATH))


def parse(text: str) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = LINE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def load(path: Optional[Path] = None) -> Dict[str, str]:
    """Values from lab.env plus derived URLs; empty when the file does not exist."""
    try:
        values = parse((path or lab_env_path()).read_text(encoding="utf-8"))
    except OSError:
        return {}
    host = values.get("LAB_HOST")
    for url, port in URLS.items():
        if host and port in values and url not in values:
            values[url] = f"http://{host}:{values[port]}"
    return values


def apply_defaults(values: Optional[Dict[str, str]] = None) -> None:
    """Use lab.env's EZRA_* settings where the user has not set their own."""
    for key, value in (load() if values is None else values).items():
        if key.startswith("EZRA_"):
            os.environ.setdefault(key, value)


def substitute(text: str, values: Dict[str, str]) -> str:
    """Replace ${VAR} with lab.env values; unknown variables are left untouched."""
    return VARIABLE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def digest(values: Dict[str, str]) -> str:
    return hashlib.sha256(repr(sorted(values.items())).encode()).hexdigest()[:16]

import os
import signal
import subprocess
from pathlib import Path

from .base import Tool

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600


def kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_shell(command: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    timeout = min(max(int(timeout), 1), MAX_TIMEOUT)
    # A new session lets us kill the whole process tree on timeout or Ctrl+C.
    process = subprocess.Popen(
        ["bash", "-c", command],
        cwd=Path.cwd(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(process)
        output, _ = process.communicate()
        text = output.decode(errors="replace")
        return f"Timed out after {timeout}s and was killed.\n{text}".rstrip()
    except KeyboardInterrupt:
        kill_group(process)
        process.wait()
        raise

    text = output.decode(errors="replace")
    return f"Exit code: {process.returncode}\n{text}".rstrip()


def preview_shell(command: str, timeout: int = DEFAULT_TIMEOUT) -> str:
    return (
        command if timeout == DEFAULT_TIMEOUT else f"{command}\n# timeout: {timeout}s"
    )


RUN_SHELL = Tool(
    name="run_shell",
    description=(
        "Run a bash command in the working directory and return its exit code and "
        "combined stdout/stderr. Each call starts a fresh non-interactive shell, so "
        "`cd` and exported variables do not persist, and commands cannot read input."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Bash command to run."},
            "timeout": {
                "type": "integer",
                "description": f"Seconds before the command is killed. Default {DEFAULT_TIMEOUT}, max {MAX_TIMEOUT}.",
            },
        },
        "required": ["command"],
    },
    func=run_shell,
    kind="shell",
    preview=preview_shell,
)

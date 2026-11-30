import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import openai
from prompt_toolkit import PromptSession, prompt
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.status import Status
from rich.syntax import Syntax

from ezra import labenv
from ezra.agent import Agent, build_system_prompt
from ezra.agent.compact import CompactError
from ezra.agent.permissions import Approval, Choice, Permissions
from ezra.agent.session import Session, SessionError, list_sessions, summary_line
from ezra.agent.settings import Settings, load_settings, project_root
from ezra.agent.tools import ALL_TOOLS, ToolKind, make_search_tool, make_status_tool
from ezra.agent.tools.lab import status_report
from ezra.gpu import GpuBusy, GpuGate
from ezra.gpu.gpu_lease import lease_dir, printable
from ezra.knowledge import KnowledgeBase, default_index_path, knowledge_paths
from ezra.llm import LLMClient

RESULT_PREVIEW_LINES = 3
ARGUMENT_PREVIEW_CHARS = 80
PREVIEW_LEXERS = {"edit": "diff", "shell": "bash"}
EXIT_COMMANDS = ("/exit", "/quit", "exit", "quit")
LISTED_SESSIONS = 20


def state_dir() -> Path:
    base = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    path = base / "ezra"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sessions_dir() -> Path:
    return state_dir() / "sessions"


class TerminalUI:
    def __init__(self, console: Console):
        self.console = console
        self._status: Optional[Status] = None
        self._live: Optional[Live] = None
        self._text = ""

    def begin_response(self) -> None:
        self._text = ""
        self._status = self.console.status("Thinking...", spinner="dots")
        self._status.start()

    def on_text(self, text: str) -> None:
        if self._live is None:
            self._stop_status()
            self._live = Live(
                console=self.console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._live.start()
        self._text += printable(text)
        self._live.update(Markdown(self._text))

    def end_response(self) -> None:
        self._stop_status()
        if self._live is not None:
            self._live.stop()
            self._live = None

    def on_tool_call(self, name: str, arguments: Dict[str, Any]) -> None:
        summary = ", ".join(
            f"{key}={self._preview(value)}" for key, value in arguments.items()
        )
        self.console.print(
            f"[bold cyan]>[/] [bold]{name}[/]({escape(printable(summary))})"
        )

    def on_tool_result(self, output: str, is_error: bool) -> None:
        lines = output.splitlines() or [""]
        shown = lines[:RESULT_PREVIEW_LINES]
        if len(lines) > RESULT_PREVIEW_LINES:
            shown.append(f"... ({len(lines) - RESULT_PREVIEW_LINES} more lines)")
        style = "red" if is_error else "dim"
        for line in shown:
            # Tool output can carry escape codes from files or commands.
            self.console.print(
                f"  [{style}]{escape(printable(line))}[/]", highlight=False
            )

    def on_notice(self, message: str) -> None:
        self.console.print(f"[yellow]{escape(message)}[/]")

    def confirm(
        self, name: str, kind: ToolKind, preview: str, rules: List[str]
    ) -> Approval:
        self.console.print(
            Panel(
                # Escape codes must not hide part of what is being approved.
                Syntax(
                    printable(preview), PREVIEW_LEXERS.get(kind, "text"), word_wrap=True
                ),
                title=f"{name} needs your approval",
                title_align="left",
                border_style="yellow",
            )
        )
        if not sys.stdin.isatty():
            self.on_notice("No terminal to ask for approval, so the action was denied.")
            return Approval(Choice.DENY)

        scope = ", ".join(rules)
        options = ["y = yes"]
        if rules:
            options.append(f"a = yes, allow {scope} for this session")
            options.append(f"p = yes, always allow {scope} in this project")
        options.append("n = no")
        self.console.print(escape("  ".join(f"[{option}]" for option in options)))

        while True:
            try:
                answer = prompt("Allow? ").strip().lower()
            except EOFError:
                return Approval(Choice.DENY)
            if answer in ("y", "yes"):
                return Approval(Choice.ONCE)
            if answer == "a" and rules:
                return Approval(Choice.SESSION)
            if answer == "p" and rules:
                return Approval(Choice.PROJECT)
            if answer in ("n", "no"):
                try:
                    feedback = prompt(
                        "Tell Ezra what to do instead (Enter to skip): "
                    ).strip()
                except EOFError:
                    feedback = ""
                return Approval(Choice.DENY, feedback)

    def _stop_status(self) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None

    @staticmethod
    def _preview(value: Any) -> str:
        text = repr(value)
        if len(text) > ARGUMENT_PREVIEW_CHARS:
            text = text[: ARGUMENT_PREVIEW_CHARS - 3] + "..."
        return text


def show_busy(busy: GpuBusy, console: Console, status_url: Optional[str]) -> None:
    """Explain why Ezra cannot answer, and show who holds the GPU without the model."""
    console.print(
        f"[yellow]Ezra 目前無法載入模型：需要約 {busy.need_mib / 1024:.1f} GiB 的 GPU 記憶體，"
        f"扣除實驗的保留量後只剩 {busy.headroom_mib / 1024:.1f} GiB。實驗結束後再試。[/]"
    )
    console.print(escape(status_report(status_url)), highlight=False)


def save_session(session: Session, agent: Agent, console: Console) -> None:
    try:
        session.save(agent.messages)
    except OSError as e:
        console.print(f"[yellow]Could not save the conversation: {escape(str(e))}[/]")


def run_turn(
    agent: Agent,
    ui: TerminalUI,
    console: Console,
    text: str,
    session: Session,
    status_url: Optional[str] = None,
) -> bool:
    try:
        return answer(agent, ui, console, text, status_url)
    finally:
        # Interrupted and failed turns leave a valid history, so they are kept too.
        save_session(session, agent, console)


def answer(
    agent: Agent,
    ui: TerminalUI,
    console: Console,
    text: str,
    status_url: Optional[str] = None,
) -> bool:
    try:
        agent.run(text, ui)
        return True
    except KeyboardInterrupt:
        ui.end_response()
        console.print("[yellow]Interrupted.[/]")
    except GpuBusy as busy:
        ui.end_response()
        show_busy(busy, console, status_url)
    except openai.APIConnectionError:
        ui.end_response()
        console.print(
            f"[red]Cannot reach the model backend at {agent.llm.config.base_url}. "
            "Is Ollama running?[/]"
        )
    except openai.APIStatusError as e:
        ui.end_response()
        console.print(
            f"[red]Model backend error ({e.status_code}): {escape(e.message)}[/]"
        )
    return False


def ask_trust(settings: Settings, console: Console) -> None:
    """Project allow rules apply only once the user accepts that exact file."""
    rules = ", ".join(map(str, settings.untrusted))
    console.print(
        f"[yellow]{escape(str(settings.untrusted_source))} allows without asking: "
        f"{escape(printable(rules))}[/]"
    )
    answer = ""
    if sys.stdin.isatty():
        try:
            answer = prompt("Trust these rules in this project? (y/N) ").strip()
        except (EOFError, KeyboardInterrupt):
            pass
    if answer.lower() in ("y", "yes"):
        settings.trust_project()
    else:
        console.print("[yellow]Ignored; Ezra will ask before these actions.[/]")


def show_permissions(permissions: Permissions, console: Console) -> None:
    settings = permissions.settings
    console.print(f"[bold]Project root[/] {permissions.root}")
    sources = ", ".join(map(str, settings.sources)) or "none"
    console.print(f"[bold]Settings files[/] {escape(sources)}")
    for title, rules in (
        ("Allow", settings.allow),
        ("Allow (this session)", permissions.session),
        ("Allow (project, not trusted)", settings.untrusted),
        ("Deny", settings.deny),
    ):
        listed = ", ".join(map(str, rules)) or "-"
        console.print(f"[bold]{title}[/] {escape(listed)}")


def repl(
    agent: Agent,
    ui: TerminalUI,
    console: Console,
    session: Session,
    status_url: Optional[str] = None,
) -> None:
    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    prompt_session = PromptSession(
        history=FileHistory(str(state_dir() / "history")), key_bindings=bindings
    )

    console.print(f"[bold]Ezra[/] [dim]· {agent.llm.config.model} · {Path.cwd()}[/]")
    console.print(
        "[dim]/clear starts a new conversation, /compact summarizes this one, "
        "/status shows GPU use, /permissions lists rules, /exit quits, "
        "Esc+Enter inserts a newline.[/]\n"
    )

    while True:
        try:
            text = prompt_session.prompt("> ").strip()
        except KeyboardInterrupt:
            continue
        except EOFError:
            break

        if not text:
            continue
        if text in EXIT_COMMANDS:
            break
        if text == "/clear":
            if session.messages:
                console.print(
                    f"[dim]Conversation cleared; resume it with --resume {session.id}.[/]"
                )
            else:
                console.print("[dim]Conversation cleared.[/]")
            agent.reset()
            session = Session(session.directory)
            continue
        if text == "/compact":
            try:
                compacted = agent.compact(ui)
            except KeyboardInterrupt:
                console.print("[yellow]Interrupted.[/]")
                continue
            except GpuBusy as busy:
                show_busy(busy, console, status_url)
                continue
            except (CompactError, openai.APIError) as e:
                console.print(f"[red]Could not compact: {escape(str(e))}[/]")
                continue
            if compacted:
                save_session(session, agent, console)
            else:
                console.print("[dim]Nothing to compact.[/]")
            continue
        if text == "/permissions":
            show_permissions(agent.permissions, console)
            continue
        if text == "/status":
            # Answered without the model, so it works while the GPU is busy.
            console.print(escape(status_report(status_url)), highlight=False)
            continue

        run_turn(agent, ui, console, text, session, status_url)
        console.print()


def rebuild_index(knowledge: Optional[KnowledgeBase], console: Console) -> int:
    if knowledge is None:
        console.print("[red]EZRA_KNOWLEDGE_PATHS is not set.[/]")
        return 1
    with console.status("Building the lab documentation index..."):
        knowledge.build()
    sources = {chunk.source for chunk in knowledge.chunks}
    mode = "hybrid" if knowledge.vectors else "keyword only"
    console.print(
        f"Indexed {len(knowledge.chunks)} chunks from {len(sources)} files ({mode}) "
        f"into {knowledge.index_path}"
    )
    for message in (knowledge.notice, knowledge.save_error):
        if message:
            console.print(f"[yellow]{escape(message)}[/]")
    return 0 if not knowledge.save_error else 1


def show_sessions(console: Console) -> None:
    sessions = list_sessions(sessions_dir(), str(Path.cwd()), LISTED_SESSIONS)
    if not sessions:
        console.print("No saved conversations in this directory.")
        return
    for session in sessions:
        console.print(escape(printable(summary_line(session))), highlight=False)
    console.print("[dim]Resume one with: ezra --resume <id>[/]")


def open_session(
    resume: Optional[str], latest: bool, console: Console
) -> Optional[Session]:
    """The conversation to resume, or None for a new one."""
    directory = sessions_dir()
    cwd = str(Path.cwd())
    if resume:
        session = Session.load(directory, resume)
        if session.cwd != cwd:
            console.print(
                f"[yellow]This conversation was started in {escape(session.cwd)}; "
                "paths in it are relative to there.[/]"
            )
        return session
    if latest:
        sessions = list_sessions(directory, cwd, limit=1)
        if sessions:
            return sessions[0]
        console.print("[yellow]No earlier conversation here; starting a new one.[/]")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ezra", description="Lab 708 QA / coding agent"
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        metavar="PROMPT",
        help="Run a single prompt non-interactively and exit.",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="latest",
        action="store_true",
        help="Continue the most recent conversation in this directory.",
    )
    parser.add_argument(
        "-r",
        "--resume",
        nargs="?",
        const="",
        metavar="ID",
        help="Resume a saved conversation; without an ID, list those in this directory.",
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Rebuild the lab documentation index and exit.",
    )
    args = parser.parse_args()

    labenv.apply_defaults()
    console = Console()
    if args.resume == "":
        show_sessions(console)
        return
    try:
        resumed = open_session(args.resume, args.latest, console)
    except SessionError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        sys.exit(1)
    root = project_root()
    settings = load_settings(root)
    for error in settings.errors:
        console.print(f"[yellow]Ignored invalid settings file {escape(error)}[/]")
    if settings.untrusted:
        ask_trust(settings, console)
    permissions = Permissions(settings, root)

    try:
        llm = LLMClient()
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        sys.exit(2)
    status_url = os.getenv("EZRA_STATUS_URL") or labenv.load().get("STATUS_URL")
    try:
        gate = GpuGate.from_env(llm.config.base_url, status_url)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        sys.exit(2)
    tools = list(ALL_TOOLS)
    knowledge = None
    if knowledge_paths():
        knowledge = KnowledgeBase(llm, knowledge_paths(), default_index_path(), gate)
        tools.append(make_search_tool(knowledge))
    # Resource tools only where the lab resource system exists.
    lab_resources = bool(status_url) or lease_dir().is_dir()
    if lab_resources:
        tools.append(make_status_tool(status_url))

    if args.index:
        sys.exit(rebuild_index(knowledge, console))

    agent = Agent(
        llm,
        tools,
        build_system_prompt(knowledge is not None, lab_resources, status_url),
        permissions,
        gate,
        llm.context_length(),
    )
    session = resumed or Session(sessions_dir())
    if resumed:
        agent.load(resumed.messages)
        console.print(f"[dim]Resumed {escape(resumed.preview())} ({resumed.id})[/]")
    ui = TerminalUI(console)

    if args.prompt is not None:
        ok = run_turn(agent, ui, console, args.prompt, session, status_url)
        sys.exit(0 if ok else 1)
    repl(agent, ui, console, session, status_url)


if __name__ == "__main__":
    main()

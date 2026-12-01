import json
from typing import Any, Dict, List, Optional, Protocol, Tuple

from ezra.gpu import GpuGate
from ezra.llm import ChatResult, LLMClient, ToolCall
from ezra.llm.client import Message
from ezra.llm.config import DEFAULT_CONTEXT_TOKENS

from .compact import (
    CompactError,
    compact_history,
    estimate_tokens,
    fit,
    history_tokens,
)
from .permissions import Approval, Choice, Decision, Permissions
from .settings import Rule
from .tools import Tool, ToolError, ToolKind

MAX_STEPS = 25
# Compact once the conversation fills this share of the context window.
COMPACT_AT = 0.75
# Largest share of the context window a single tool result may take.
TOOL_OUTPUT_SHARE = 0.25
INTERRUPTED = "[Interrupted before this tool finished.]"


def denial_message(feedback: str) -> str:
    message = "The user denied this action. Do not retry it unchanged."
    if feedback:
        message += f" The user said: {feedback}"
    return message


class AgentUI(Protocol):
    def begin_response(self) -> None: ...

    def on_text(self, text: str) -> None: ...

    def end_response(self) -> None: ...

    def on_tool_call(self, name: str, arguments: Dict[str, Any]) -> None: ...

    def on_tool_result(self, output: str, is_error: bool) -> None: ...

    def on_notice(self, message: str) -> None: ...

    def confirm(
        self, name: str, kind: ToolKind, preview: str, rules: List[str]
    ) -> Approval: ...


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        tools: List[Tool],
        system_prompt: str,
        permissions: Optional[Permissions] = None,
        gate: Optional[GpuGate] = None,
        context_tokens: Optional[int] = None,
    ):
        self.llm = llm
        self.gate = gate
        self.tools = {tool.name: tool for tool in tools}
        self.permissions = permissions or Permissions()
        self.system_prompt = system_prompt
        # None turns automatic compaction off.
        self.context_tokens = context_tokens
        self.messages: List[Message] = []
        # Message count and token total the backend reported for the last reply.
        self._measured: Optional[Tuple[int, int]] = None
        self.reset()

    def reset(self) -> None:
        self.load([])

    def load(self, history: List[Message]) -> None:
        """Start from an earlier conversation, under the current system prompt."""
        self.messages = [{"role": "system", "content": self.system_prompt}] + history
        self._measured = None

    def context_used(self, schemas: List[Dict]) -> int:
        if self._measured and self._measured[0] <= len(self.messages):
            count, tokens = self._measured
            return tokens + history_tokens(self.messages[count:])
        return history_tokens(self.messages) + estimate_tokens(json.dumps(schemas))

    def compact(self, ui: AgentUI, in_turn: bool = False) -> bool:
        """Summarize older messages; False when there was nothing to compact.

        Raises CompactError when the model gives no usable summary.
        """
        history = self.messages[1:]
        if not history:
            return False
        if self.gate:
            self.gate.ensure(self.llm.config.model, "EZRA_MODEL_VRAM_MIB")
        ui.begin_response()
        try:
            compacted = compact_history(
                self.llm,
                history,
                self.context_tokens or DEFAULT_CONTEXT_TOKENS,
                in_turn,
            )
        finally:
            ui.end_response()
        if compacted is None:
            return False
        before, after = history_tokens(history), history_tokens(compacted)
        self.load(compacted)
        ui.on_notice(f"Compacted about {before} tokens of history into {after}.")
        return True

    def run(self, user_input: str, ui: AgentUI) -> None:
        if self.gate:
            notice = self.gate.reservation_notice(
                self.llm.config.model, "EZRA_MODEL_VRAM_MIB"
            )
            if notice:
                ui.on_notice(notice)
        self.messages.append({"role": "user", "content": user_input})
        schemas = [tool.schema() for tool in self.tools.values()]
        compact_failed = False

        try:
            for _ in range(MAX_STEPS):
                if self.gate:
                    self.gate.ensure(self.llm.config.model, "EZRA_MODEL_VRAM_MIB")
                if (
                    self.context_tokens
                    and not compact_failed
                    and self.context_used(schemas) > self.context_tokens * COMPACT_AT
                ):
                    try:
                        self.compact(ui, in_turn=True)
                    except CompactError as e:
                        # Retrying every step would only repeat the same slow call.
                        compact_failed = True
                        ui.on_notice(f"Could not compact the conversation: {e}.")
                ui.begin_response()
                try:
                    result = self.llm.stream_chat(
                        self.messages, tools=schemas, on_text=ui.on_text
                    )
                finally:
                    ui.end_response()

                self.messages.append(self._assistant_message(result))
                if result.total_tokens:
                    self._measured = (len(self.messages), result.total_tokens)
                if not result.tool_calls:
                    return

                for call in result.tool_calls:
                    output = self._fit_output(self._execute(call, ui))
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": output}
                    )

            ui.on_notice(f"Stopped after {MAX_STEPS} steps without a final answer.")
        except BaseException:
            # Keep the history valid for the next turn and for saved sessions.
            self._close_pending_calls()
            raise

    def _fit_output(self, output: str) -> str:
        """Keep one tool result from filling the context window on its own."""
        if not self.context_tokens:
            return output
        return fit(output, int(self.context_tokens * TOOL_OUTPUT_SHARE))

    def _execute(self, call: ToolCall, ui: AgentUI) -> str:
        output, is_error = self._dispatch(call, ui)
        ui.on_tool_result(output, is_error)
        return output

    def _dispatch(self, call: ToolCall, ui: AgentUI) -> Tuple[str, bool]:
        try:
            arguments = json.loads(call.arguments) if call.arguments.strip() else {}
        except json.JSONDecodeError as e:
            ui.on_tool_call(call.name, {})
            return f"Error: arguments are not valid JSON ({e}).", True
        if not isinstance(arguments, dict):
            ui.on_tool_call(call.name, {})
            return "Error: arguments must be a JSON object.", True
        ui.on_tool_call(call.name, arguments)

        tool = self.tools.get(call.name)
        if tool is None:
            return f"Error: unknown tool '{call.name}'.", True

        try:
            decision, rule = self.permissions.check(tool, arguments)
            if decision is Decision.DENY:
                return f"Blocked by the deny rule {rule} in the settings.", True
            if decision is Decision.ASK:
                rules = self.permissions.suggested_rules(tool, arguments)
                approval = ui.confirm(
                    tool.name,
                    tool.kind,
                    tool.render_preview(arguments),
                    [str(r) for r in rules],
                )
                if approval.choice is Choice.DENY:
                    return denial_message(approval.feedback), True
                if approval.choice in (Choice.SESSION, Choice.PROJECT):
                    self._remember(rules, approval.choice, ui)
            return tool.run(arguments), False
        except ToolError as e:
            return f"Error: {e}", True
        except TypeError as e:
            # Raised when the model passes missing, unexpected or mistyped arguments.
            return f"Error: invalid arguments for {call.name}: {e}", True

    def _remember(self, rules: List[Rule], choice: Choice, ui: AgentUI) -> None:
        try:
            saved = self.permissions.remember(rules, choice)
        except (OSError, ValueError) as e:
            ui.on_notice(f"Could not save the rule to the project settings: {e}")
            self.permissions.remember(rules, Choice.SESSION)
            return
        if saved:
            ui.on_notice(f"Saved {', '.join(map(str, rules))} to {saved}.")

    def _close_pending_calls(self) -> None:
        """Answer tool calls left open by an interrupt so the history stays valid."""
        answered = set()
        for message in reversed(self.messages):
            if message["role"] == "tool":
                answered.add(message["tool_call_id"])
            elif message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    if call["id"] not in answered:
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": INTERRUPTED,
                            }
                        )
                return
            else:
                return

    @staticmethod
    def _assistant_message(result: ChatResult) -> Message:
        message: Message = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in result.tool_calls
            ]
        return message

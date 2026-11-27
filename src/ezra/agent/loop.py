import json
from typing import Any, Dict, List, Protocol, Tuple

from ezra.llm import ChatResult, LLMClient, ToolCall
from ezra.llm.client import Message

from .permissions import Approval, Choice, Permissions
from .tools import Tool, ToolError, ToolKind

MAX_STEPS = 25
INTERRUPTED = "[Interrupted by the user before this tool finished.]"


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
        self, name: str, kind: ToolKind, preview: str, always_label: str
    ) -> Approval: ...


class Agent:
    def __init__(self, llm: LLMClient, tools: List[Tool], system_prompt: str):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.permissions = Permissions()
        self.system_prompt = system_prompt
        self.messages: List[Message] = []
        self.reset()

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def run(self, user_input: str, ui: AgentUI) -> None:
        self.messages.append({"role": "user", "content": user_input})
        schemas = [tool.schema() for tool in self.tools.values()]

        try:
            for _ in range(MAX_STEPS):
                ui.begin_response()
                try:
                    result = self.llm.stream_chat(
                        self.messages, tools=schemas, on_text=ui.on_text
                    )
                finally:
                    ui.end_response()

                self.messages.append(self._assistant_message(result))
                if not result.tool_calls:
                    return

                for call in result.tool_calls:
                    output = self._execute(call, ui)
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": output}
                    )

            ui.on_notice(f"Stopped after {MAX_STEPS} steps without a final answer.")
        except KeyboardInterrupt:
            self._close_pending_calls()
            raise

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
        ui.on_tool_call(call.name, arguments)

        tool = self.tools.get(call.name)
        if tool is None:
            return f"Error: unknown tool '{call.name}'.", True

        try:
            if not self.permissions.is_allowed(tool, arguments):
                approval = ui.confirm(
                    tool.name,
                    tool.kind,
                    tool.render_preview(arguments),
                    self.permissions.always_label(tool, arguments),
                )
                if approval.choice is Choice.DENY:
                    return denial_message(approval.feedback), True
                if approval.choice is Choice.ALWAYS:
                    self.permissions.allow_always(tool, arguments)
            return tool.run(arguments), False
        except ToolError as e:
            return f"Error: {e}", True
        except TypeError as e:
            # Raised when the model passes missing, unexpected or mistyped arguments.
            return f"Error: invalid arguments for {call.name}: {e}", True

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

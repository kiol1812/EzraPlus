import json
from typing import Any, Dict, List, Protocol

from ezra.llm import ChatResult, LLMClient, ToolCall
from ezra.llm.client import Message

from .tools import Tool, ToolError

MAX_STEPS = 25
INTERRUPTED = "[Interrupted by the user before this tool finished.]"


class AgentUI(Protocol):
    def begin_response(self) -> None: ...

    def on_text(self, text: str) -> None: ...

    def end_response(self) -> None: ...

    def on_tool_call(self, name: str, arguments: Dict[str, Any]) -> None: ...

    def on_tool_result(self, output: str, is_error: bool) -> None: ...

    def on_notice(self, message: str) -> None: ...


class Agent:
    def __init__(self, llm: LLMClient, tools: List[Tool], system_prompt: str):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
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
        tool = self.tools.get(call.name)
        try:
            arguments = json.loads(call.arguments) if call.arguments.strip() else {}
        except json.JSONDecodeError as e:
            arguments = {}
            error = f"Error: arguments are not valid JSON ({e})."
        else:
            error = None if tool else f"Error: unknown tool '{call.name}'."

        ui.on_tool_call(call.name, arguments)
        if error:
            ui.on_tool_result(error, is_error=True)
            return error

        try:
            output = tool.run(arguments)
        except ToolError as e:
            output = f"Error: {e}"
            ui.on_tool_result(output, is_error=True)
            return output
        except TypeError as e:
            # Raised when the model passes missing or unexpected arguments.
            output = f"Error: invalid arguments for {call.name}: {e}"
            ui.on_tool_result(output, is_error=True)
            return output

        ui.on_tool_result(output, is_error=False)
        return output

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

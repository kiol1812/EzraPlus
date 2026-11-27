from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional

MAX_OUTPUT_CHARS = 20_000

ToolKind = Literal["read", "edit", "shell"]


class ToolError(Exception):
    """An expected failure whose message is returned to the model as the tool result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., str]
    kind: ToolKind = "read"
    # Renders what the tool is about to do, shown when asking for permission.
    preview: Optional[Callable[..., str]] = None

    @property
    def read_only(self) -> bool:
        return self.kind == "read"

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, arguments: Dict[str, Any]) -> str:
        return truncate(self.func(**arguments))

    def render_preview(self, arguments: Dict[str, Any]) -> str:
        if self.preview is None:
            return ", ".join(f"{key}={value!r}" for key, value in arguments.items())
        return self.preview(**arguments)


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"

from dataclasses import dataclass
from typing import Any, Callable, Dict

MAX_OUTPUT_CHARS = 20_000


class ToolError(Exception):
    """An expected failure whose message is returned to the model as the tool result."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., str]
    read_only: bool = True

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


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} characters]"

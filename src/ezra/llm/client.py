import urllib.error
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessage

from ezra.gpu.gpu_lease import ollama_request, ollama_root

from .config import DEFAULT_CONTEXT_TOKENS, LLMConfig

Message = Dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatResult:
    content: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    # Prompt plus reply tokens as counted by the backend, when it reports usage.
    total_tokens: Optional[int] = None


class LLMClient:
    """Thin wrapper over an OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.from_env()
        self._client = OpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key
        )
        self._async_client = AsyncOpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key
        )

    def chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletionMessage:
        kwargs: Dict[str, Any] = {"tools": tools} if tools else {}
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            **kwargs,
        )
        return response.choices[0].message

    async def stream(self, messages: List[Message]) -> AsyncIterator[str]:
        stream = await self._async_client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def stream_chat(
        self,
        messages: List[Message],
        tools: Optional[List[Dict]] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> ChatResult:
        """Stream a reply, passing text deltas to on_text and reassembling tool calls."""
        kwargs = {"tools": tools} if tools else {}
        stream = self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            stream=True,
            stream_options={"include_usage": True},
            **kwargs,
        )

        content: List[str] = []
        calls: Dict[int, ToolCall] = {}
        total_tokens = None
        try:
            for chunk in stream:
                # Usage comes in a final chunk without choices.
                if chunk.usage:
                    total_tokens = chunk.usage.total_tokens
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content.append(delta.content)
                    if on_text:
                        on_text(delta.content)
                # Tool calls arrive in fragments keyed by index.
                for fragment in delta.tool_calls or []:
                    call = calls.setdefault(fragment.index, ToolCall("", "", ""))
                    if fragment.id:
                        call.id = fragment.id
                    if fragment.function:
                        call.name += fragment.function.name or ""
                        call.arguments += fragment.function.arguments or ""
        finally:
            stream.close()

        tool_calls = []
        for index in sorted(calls):
            call = calls[index]
            call.id = call.id or f"call_{index}"
            tool_calls.append(call)
        return ChatResult("".join(content), tool_calls, total_tokens)

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = self._client.embeddings.create(
            model=self.config.embedding_model, input=texts
        )
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]

    def context_length(self) -> int:
        """EZRA_CONTEXT_TOKENS, else the num_ctx the Ollama model was built with."""
        if self.config.context_tokens:
            return self.config.context_tokens
        try:
            info = ollama_request(
                ollama_root(self.config.base_url),
                "/api/show",
                {"model": self.config.model},
            )
        except (OSError, ValueError, urllib.error.URLError):
            return DEFAULT_CONTEXT_TOKENS
        for line in str(info.get("parameters", "")).splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit():
                return int(parts[1])
        return DEFAULT_CONTEXT_TOKENS

    def warmup(self) -> bool:
        print(f"[LLM] Warming up {self.config.model} at {self.config.base_url}...")
        try:
            self.chat([{"role": "user", "content": "ping"}])
            print("[LLM] Model warmed up successfully.")
            return True
        except Exception as e:
            print(f"[Warning][LLM] Failed to warm up model: {e}")
            return False

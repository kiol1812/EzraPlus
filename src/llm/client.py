from typing import Any, AsyncIterator, Dict, List, Optional

from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessage

from .config import LLMConfig

Message = Dict[str, Any]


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
        self, messages: List[Message], tools: Optional[List[Dict]] = None
    ) -> ChatCompletionMessage:
        kwargs = {"tools": tools} if tools else {}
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

    def warmup(self) -> bool:
        print(f"[LLM] Warming up {self.config.model} at {self.config.base_url}...")
        try:
            self.chat([{"role": "user", "content": "ping"}])
            print("[LLM] Model warmed up successfully.")
            return True
        except Exception as e:
            print(f"[Warning][LLM] Failed to warm up model: {e}")
            return False

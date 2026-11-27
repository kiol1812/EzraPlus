# Smoke test for the configured backend: uv run python -m ezra.llm

import asyncio
import json
import sys

from .client import LLMClient

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


async def collect_stream(client: LLMClient) -> str:
    messages = [{"role": "user", "content": "Count from 1 to 5, separated by spaces."}]
    return "".join([chunk async for chunk in client.stream(messages)])


def main() -> int:
    client = LLMClient()
    print(f"base_url: {client.config.base_url}")
    print(f"model:    {client.config.model}")

    failures = 0

    try:
        reply = client.chat([{"role": "user", "content": "Reply with exactly: pong"}])
        print(f"[chat]   {reply.content!r}")
    except Exception as e:
        print(f"[chat]   FAILED: {e}")
        return 1

    try:
        print(f"[stream] {asyncio.run(collect_stream(client))!r}")
    except Exception as e:
        print(f"[stream] FAILED: {e}")
        failures += 1

    try:
        reply = client.chat(
            [{"role": "user", "content": "What is the weather in Keelung?"}],
            tools=[WEATHER_TOOL],
        )
        if reply.tool_calls:
            call = reply.tool_calls[0].function
            print(f"[tools]  {call.name}({json.loads(call.arguments)})")
        else:
            print(f"[tools]  FAILED: no tool call, replied {reply.content!r}")
            failures += 1
    except Exception as e:
        print(f"[tools]  FAILED: {e}")
        failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

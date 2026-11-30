from typing import List, Optional

from ezra.llm import LLMClient
from ezra.llm.client import Message

SUMMARY_PREFIX = "[Summary of the earlier conversation]"
OMITTED = "[... earlier messages omitted ...]"
SUMMARY_TOKENS = 1024
PROMPT_MARGIN_TOKENS = 512
FIT_NOTE = "\n[Output shortened to fit the context window; read narrower parts if more is needed.]"
MESSAGE_CHARS = 4000
TOOL_CHARS = 1500
CLIP_MARKER_CHARS = 50

SUMMARY_PROMPT = """You condense a conversation between a user and Ezra, a coding assistant in a terminal, so that Ezra can continue it from your summary alone.
Keep:
- what the user asked for, and their preferences and decisions;
- files read or changed, with paths and the details that matter (names, line numbers, values);
- commands run and their results, including errors and how they were resolved;
- what is finished and what is still open, including actions the user denied and why.
Leave out pleasantries and tool output that no longer matters.
Write in the language the user writes in, in at most about 400 words.
Reply with the summary only."""
SUMMARY_REQUEST = """Summarize this conversation:

<conversation>
{transcript}
</conversation>"""


class CompactError(Exception):
    pass


def estimate_tokens(text: str) -> int:
    # About four ASCII characters per token; CJK characters are roughly one each.
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    return ascii_chars // 4 + (len(text) - ascii_chars) + 1


def message_tokens(message: Message) -> int:
    text = message.get("content") or ""
    for call in message.get("tool_calls", []):
        function = call["function"]
        text += function.get("name", "") + function.get("arguments", "")
    return estimate_tokens(text) + 4


def history_tokens(messages: List[Message]) -> int:
    return sum(map(message_tokens, messages))


def is_summary(message: Message) -> bool:
    return message["role"] == "user" and (message.get("content") or "").startswith(
        SUMMARY_PREFIX
    )


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    # Leave room for the marker so clipped text stays within limit and is not clipped again.
    half = max(limit - CLIP_MARKER_CHARS, 0) // 2
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n[... {omitted} characters omitted ...]\n{text[-half:]}"


def fit(text: str, budget: int) -> str:
    """Clip text until its estimate fits budget tokens."""
    if estimate_tokens(text) <= budget:
        return text
    limit = len(text)
    while limit > 200 and estimate_tokens(text) > budget:
        limit //= 2
        text = clip(text, limit)
    return text + FIT_NOTE


def render(message: Message) -> str:
    content = message.get("content") or ""
    if message["role"] == "tool":
        return f"[tool result]\n{clip(content, TOOL_CHARS)}"
    parts = [f"[{message['role']}]\n{clip(content, MESSAGE_CHARS)}"] if content else []
    for call in message.get("tool_calls", []):
        function = call["function"]
        arguments = clip(function.get("arguments", ""), TOOL_CHARS)
        parts.append(f"[tool call] {function.get('name', '')}({arguments})")
    return "\n".join(parts) or f"[{message['role']}]"


def transcript(messages: List[Message], budget: int) -> str:
    """Render messages as text, dropping the oldest ones (but not a summary) past budget."""
    entries = [render(m) for m in messages]
    costs = [estimate_tokens(e) for e in entries]
    if sum(costs) <= budget:
        return "\n\n".join(entries)

    head: List[str] = []
    if is_summary(messages[0]):
        head = [entries[0]]
        budget -= costs[0]
        entries, costs = entries[1:], costs[1:]
    tail: List[str] = []
    for entry, cost in zip(reversed(entries), reversed(costs)):
        if cost > budget:
            # Keep part of the entry that does not fit rather than nothing.
            if budget > 100:
                tail.append(fit(entry, budget))
            break
        tail.append(entry)
        budget -= cost
    return "\n\n".join(head + [OMITTED] + tail[::-1])


def summarize(llm: LLMClient, messages: List[Message], context_tokens: int) -> str:
    # Small windows leave less room for the reply and the margin.
    summary_tokens = min(SUMMARY_TOKENS, context_tokens // 4)
    budget = (
        context_tokens - summary_tokens - min(PROMPT_MARGIN_TOKENS, context_tokens // 8)
    )
    budget -= estimate_tokens(SUMMARY_PROMPT + SUMMARY_REQUEST)
    request = SUMMARY_REQUEST.format(transcript=transcript(messages, max(budget, 256)))
    reply = llm.chat(
        [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": request},
        ],
        max_tokens=summary_tokens,
    )
    text = (reply.content or "").strip()
    if not text:
        raise CompactError("the model returned an empty summary")
    return text


def turn_start(messages: List[Message]) -> Optional[int]:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["role"] == "user" and not is_summary(messages[index]):
            return index
    return None


def clip_seen_results(turn: List[Message]) -> List[Message]:
    """Shorten tool results the model has already answered with a later message."""
    last = max((i for i, m in enumerate(turn) if m["role"] == "assistant"), default=-1)
    clipped = []
    for index, message in enumerate(turn):
        content = message.get("content") or ""
        if message["role"] == "tool" and index < last and len(content) > TOOL_CHARS:
            message = {**message, "content": clip(content, TOOL_CHARS)}
        clipped.append(message)
    return clipped


def summary_message(
    llm: LLMClient, messages: List[Message], context_tokens: int
) -> Message:
    content = f"{SUMMARY_PREFIX}\n{summarize(llm, messages, context_tokens)}"
    return {"role": "user", "content": content}


def compact_history(
    llm: LLMClient, messages: List[Message], context_tokens: int, in_turn: bool
) -> Optional[List[Message]]:
    """Replace older messages (the system prompt excluded) with a summary.

    Between turns everything is summarized. In the middle of a turn the turn is
    kept, since the model is still working from it, and only results it has
    already used are shortened. None means there was nothing to compact.
    """
    if not messages or (len(messages) == 1 and is_summary(messages[0])):
        return None
    if not in_turn:
        return [summary_message(llm, messages, context_tokens)]

    start = turn_start(messages)
    if start is None:
        return None
    old, turn = messages[:start], clip_seen_results(messages[start:])
    if old and not (len(old) == 1 and is_summary(old[0])):
        old = [summary_message(llm, old, context_tokens)]
    elif turn == messages[start:]:
        return None
    return old + turn

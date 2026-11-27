from ezra.knowledge import KnowledgeBase

from .base import Tool


def make_search_tool(knowledge: KnowledgeBase) -> Tool:
    def search_lab_docs(query: str, top_k: int = 4) -> str:
        hits, note = knowledge.search(query, min(max(int(top_k), 1), 10))
        parts = [f"Note: {note}"] if note else []
        if not hits:
            parts.append("No matching sections in the lab documentation.")
        for number, hit in enumerate(hits, 1):
            parts.append(f"[{number}] {hit.chunk.id}\n{hit.chunk.text}")
        return "\n\n".join(parts)

    return Tool(
        name="search_lab_docs",
        description=(
            "Search the Lab 708 server documentation: accounts, remote desktop, "
            "Gitea Actions, the uv / Safe Python workflow, GPU and resource policy. "
            "Returns the most relevant sections, each headed by its source."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for, in Chinese or English.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of sections to return. Default 4, max 10.",
                },
            },
            "required": ["query"],
        },
        func=search_lab_docs,
    )

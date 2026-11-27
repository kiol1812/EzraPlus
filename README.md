# EzraPlus

EzraPlus is a **QA / coding agent for the Lab 708 server**. It answers questions about the lab environment (accounts, remote desktop, Gitea Actions, `uv` workflow, resource policy) and works alongside users in their own workspace, in the style of Claude Code.

> [!NOTE]
> This project started as a document-based RAG QA system (Ezra) and is being reworked. The current code still reflects the RAG version: a FastAPI web UI backed by an Ollama model, ChromaDB, and BM25 hybrid retrieval. See [`docs/design.md`](docs/design.md) for the target architecture and roadmap.

## Target Environment

| Item     | Lab server                                  | Development              |
| -------- | ------------------------------------------- | ------------------------ |
| OS       | Arch Linux (Hyprland local, XFCE over RDP)  | Arch Linux               |
| GPU      | NVIDIA RTX 5090 (32 GB)                     | Laptop GPU or none       |
| Model    | Local weights served on the lab machine     | Small local / remote one |
| Accounts | Multiple Linux users, shared `user` account | Single user              |

## Prerequisites

- **Python 3.11+**
- **uv**
- **Ollama**, with the `ezra` model built from the Modelfile for your machine (it sets the quant and context length):
  ```shell
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M && ollama create ezra -f deploy/ollama/Modelfile.dev   # laptop
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0 && ollama create ezra -f deploy/ollama/Modelfile.lab     # lab server
  ```

## Setup

```shell
git clone git@github.com:kiol1812/EzraPlus.git
cd EzraPlus
uv sync
```

## Configuration

The model backend is any OpenAI-compatible endpoint, configured with environment variables (fish):

```shell
set -Ux EZRA_BASE_URL "http://127.0.0.1:11434/v1"   # default: local Ollama
set -Ux EZRA_MODEL "ezra"                           # default: ezra
set -Ux HF_TOKEN "your_hugging_face_access_token"   # embedding model download
```

`-Ux` sets a universal, exported variable that persists across shell restarts; use `-gx` for the current session only. `EZRA_API_KEY` and `EZRA_TEMPERATURE` are also read, defaulting to `ollama` and `0`.

Check that the backend works (plain reply, streaming, tool call):

```shell
uv run python -m ezra.llm
```

## Usage

Start the terminal agent in the directory you want to work in:

```shell
uv run ezra                 # interactive; /clear resets, /exit (or exit) quits, Esc+Enter inserts a newline
uv run ezra -p "question"   # one prompt, then exit
```

Tools and permissions:

| Tool                              | Default                    |
| --------------------------------- | -------------------------- |
| `read_file`, `list_files`, `grep` | Runs without asking        |
| `edit_file`, `write_file`         | Shows a diff and asks      |
| `run_shell` (bash)                | Shows the command and asks |

At the prompt, `y` allows once, `a` allows for the session, `p` allows and saves the rule to `.ezra/settings.json`, and `n` denies (you can tell Ezra what to do instead). Edits to files outside the project root (the git top level, or the working directory) always ask. Without a terminal, for example `-p` in a pipe, edits and commands are denied.

Rules live in `~/.config/ezra/settings.json` (user) and `<project>/.ezra/settings.json` (project); `/permissions` lists the active ones:

```json
{
  "permissions": {
    "allow": [
      "run_shell(uv run pytest:*)",
      "run_shell(git status)",
      "edit_file(src/**)"
    ],
    "deny": ["run_shell(rm -rf:*)", "read_file(.env)"]
  }
}
```

- `tool` matches every call; `tool(spec)` narrows it. For `run_shell`, the spec is an exact command, or a prefix ending in `:*`. For file tools it is a glob relative to the project root.
- Deny rules win and block the call without asking. They check every segment of a chained command.
- Allow prefix rules never match commands containing `;`, `&`, `|`, `$`, backticks, parentheses or redirections, so `git status && rm -rf ~` does not slip through `git status:*`.

Input history is kept in `~/.local/state/ezra/`.

Start the web UI (chat at `/`, knowledge base editor at `/editor`):

```shell
uv run python main.py
```

## Project Layout

```
main.py             FastAPI app: upload, chat streaming, knowledge base clear
pages/              Web UI (chat, editor)
deploy/ollama/       Modelfiles that build the `ezra` model per machine
src/ezra/
  cli.py            Terminal UI (rich + prompt_toolkit), `ezra` entry point
  agent/            Tool loop, system prompt, tools
  llm/              OpenAI-compatible client, env config, smoke test
src/ezra/rag/       RAG pipeline used by the web UI
  basic_agent.py    Multi-turn chat agent
  parser.py         PDF parsing (pymupdf4llm)
  chunkers.py       Plain text / article-based chunkers
  storage.py        ChromaDB dense + BM25 sparse retrieval
evals/              Tool-calling evaluation (`uv run python evals/tool_calling.py`)
docs/design.md      Target architecture, constraints, roadmap
```

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

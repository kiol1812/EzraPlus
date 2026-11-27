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
- **Ollama**, with the model pulled from Hugging Face:
  ```shell
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M   # laptop
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0     # lab server
  ```

## Setup

```shell
git clone git@github.com:kiol1812/EzraPlus.git
cd EzraPlus
uv sync
```

## Configuration

Environment variables (fish):

```shell
set -Ux HF_TOKEN "your_hugging_face_access_token"
set -Ux OLLAMA_MODEL "model_name"
set -Ux OLLAMA_BASE_URL "http://127.0.0.1:11434"   # optional
```

`-Ux` sets a universal, exported variable that persists across shell restarts; use `-gx` for the current session only.

## Usage

Start the web UI (chat at `/`, knowledge base editor at `/editor`):

```shell
uv run python main.py
```

## Project Layout

```
main.py             FastAPI app: upload, chat streaming, knowledge base clear
pages/              Web UI (chat, editor)
src/agent/
  basic_agent.py    LangChain agent wrapper (Ollama)
  parser.py         PDF parsing (pymupdf4llm)
  chunkers.py       Plain text / article-based chunkers
  storage.py        ChromaDB dense + BM25 sparse retrieval
docs/design.md      Target architecture, constraints, roadmap
```

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

# Design

Status: draft, core decisions settled (see [Decisions](#decisions)). The lab server management architecture this agent serves is itself still being planned (see the Lab Server document in `typst_playground/server`).

## Goals

1. **Lab QA**: answer questions about the lab server: account creation, remote desktop, Gitea Actions workflows, the `uv` / Safe Python policy, and so on. The answers are grounded in the lab documentation.
2. **Coding agent**: help a user inside their own workspace in the style of Claude Code. The agent reads and edits files in the current project, runs commands, and explains failures, with the user approving actions.
3. **Multi-user**: every lab member uses it from their own Linux account at the same time, locally or over RDP.

## Constraints

| Constraint                                                        | Consequence                                                                                                                                                                      |
| ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One RTX 5090 (32 GB) shared with members' experiments             | The model must not starve training jobs. Load it on demand and unload it when idle, and make it visible to the Safe Python resource check.                                       |
| Several users at once                                             | Use one shared inference backend that queues or batches requests, never one model copy per user.                                                                                 |
| Tools must act with the invoking user's permissions               | Run the agent loop and its tools in the user's own process. Only inference is shared.                                                                                            |
| Developed on a laptop, deployed by `git clone` on the lab machine | Configure the model backend through an endpoint and model name (OpenAI-compatible API), so the same code runs against a small local model on the laptop and the 5090 in the lab. |
| Lab docs contain sensitive values (passwords)                     | Redact credentials before indexing; the QA corpus is readable by every user. Addresses such as the RDP IP stay, since they answer common questions.                              |

## Architecture

```
 alice (own account)         bob (own account)
 ┌──────────────────┐        ┌──────────────────┐
 │ ezra CLI         │        │ ezra CLI         │   agent loop + tools
 │ cwd = ~/proj     │        │ cwd = ~/exp      │   run as the user
 └──┬───────────┬───┘        └──┬───────────┬───┘
    │           │ retrieval     │           │
    │           ▼ (read-only)   │           ▼
    │   ┌──────────────────────────────────────┐
    │   │ lab knowledge index (shared)         │
    │   └──────────────────────────────────────┘
    │ check GPU lease, then HTTP 127.0.0.1
    ▼                           ▼
 ┌─────────────────────────────────────────────┐
 │ Ollama  (shared `user` account)             │   OpenAI-compatible API
 │ ezra (gemma-4-12b-it) + embeddinggemma      │   OLLAMA_NUM_PARALLEL slots
 │ keep_alive 10m                              │
 └─────────────────────────────────────────────┘
    ▲ unload (keep_alive 0) when a lease is granted
 ┌──┴──────────────────────────────────────────┐
 │ uv run resource check (Safe Python)         │   writes / clears GPU lease
 └─────────────────────────────────────────────┘
```

- **Inference service**: one Ollama instance per machine under the shared `user` account, as a systemd user service with lingering enabled so it survives logouts. It binds to `127.0.0.1` only.
- **Agent client** (`ezra`) is started by each user in their own terminal. It holds the conversation, the tool loop, permission prompts, and per-user session state under `~/.local/state/ezra`. Tools run as that user, so Linux permissions isolate users from each other without any extra mechanism.
- **Knowledge index**: a JSON index built from the lab docs (see [Knowledge base](#knowledge-base-hybrid-retrieval-over-the-lab-docs)). The agent calls it through the `search_lab_docs` tool instead of always prepending retrieved context.

Running the whole agent centrally under `user` was rejected. Tools would execute as `user`, so they could not touch members' files without loosening permissions, and they could reach other members' files.

## Decisions

### GPU policy: idle unload, experiments take priority

The model is loaded on the first request and unloaded after 10 minutes idle (`OLLAMA_KEEP_ALIVE=10m`). Experiments always win:

1. An experiment takes a **GPU lease**: a JSON file (user, PID, reserved VRAM, command, start time) in the sticky, tmpfs directory `/run/gpu-leases/`. The reference writer `ezra-gpu run --vram 20G -- <cmd>` admits the experiment if it fits, unloads Ollama models only when it would not fit otherwise, and removes the lease when the command exits. The `uv run` wrapper and Gitea Actions jobs call it.
2. Before every model call, the agent client checks the leases against `nvidia-smi`. A model that is not loaded may load only if it fits in `min(free VRAM, total − reserved − Ollama's current use)`; otherwise the turn ends with a message naming who holds the GPU. There is no fallback to a smaller model or CPU. The embedding model follows the same rule and falls back to keyword search.
3. A lease whose PID no longer exists is stale and ignored; writers delete their own stale leases.
4. The model's VRAM need comes from `EZRA_MODEL_VRAM_MIB` / `EZRA_EMBEDDING_VRAM_MIB`, or is estimated as 1.2 × the weights on disk + 512 MiB. Measure the real values on the lab machine and set them.

The full contract is in [`gpu-lease.md`](gpu-lease.md). Experiments that skip the wrapper are not protected. The check lives in the client: all lab members are trusted, so a bypass is not a concern; if races between clients become a problem, the check moves into a thin proxy in front of Ollama. Without the lease directory (development laptops), no checks run.

### Inference engine: Ollama

Ollama has built-in idle unloading (`keep_alive`) and parallel slots (`OLLAMA_NUM_PARALLEL`), which match the GPU policy directly, and it pulls GGUF files straight from Hugging Face. The client only speaks the OpenAI-compatible API (`/v1/chat/completions`), so it can switch to llama.cpp server or vLLM later by changing the endpoint.

### Model: `unsloth/gemma-4-12b-it-GGUF`

Pulled from Hugging Face through Ollama. Each machine builds a model named `ezra` from its Modelfile in `deploy/ollama/`, which fixes the quant and the context length; the client's default `EZRA_MODEL` is `ezra` everywhere.

| Machine                    | Modelfile       | Quant    | Size    | Context | Notes                                                      |
| -------------------------- | --------------- | -------- | ------- | ------- | ---------------------------------------------------------- |
| Lab, RTX 5090 (32 GB)      | `Modelfile.lab` | `Q8_0`   | 12.7 GB | 32k     | Leaves room for KV cache of several parallel slots         |
| Laptop, GTX 1650 Ti (4 GB) | `Modelfile.dev` | `Q4_K_M` | 7.1 GB  | 16k     | Partially offloaded to CPU; slow, but same model behaviour |

The context length must be set in the Modelfile: Ollama sizes its default context by VRAM (4k on the laptop) and silently truncates the oldest messages beyond it, and its `/v1` endpoint ignores `options.num_ctx`. Tool-calling reliability of the 12B model is the main risk; the agent loop needs a small tool-calling evaluation early on, and the model may be revisited based on it.

Tool-calling evaluation (`evals/tool_calling.py`, laptop, `Modelfile.dev`, 2026-11-27): 9/9 cases pass. These cover locating a definition, reading a config value, a single edit, an edit whose target string is not unique, creating and running a script, fixing a bug until a test passes, a rename across files, honouring a denied delete, and answering from the lab docs without leaking a redacted password. In the non-unique edit case the model hit two `edit_file` errors and recovered by adding context, which is the intended behaviour. Each case takes 1 to 2.5 minutes on the laptop because most layers run on the CPU; rerun the evaluation on the lab machine after deployment.

### Agent framework: custom tool loop

A small loop over the OpenAI-compatible API with tool calls, written in-house. A coding agent needs tight control over permission prompts, streaming, interruption, and context compaction, and LangChain / LangGraph abstractions get in the way of that. The LangChain dependencies are dropped once the loop replaces `basic_agent.py`.

### Permission model: Claude Code style

| Tool class                                    | Default              |
| --------------------------------------------- | -------------------- |
| Read file, list / search files, lab knowledge | Run without asking   |
| Edit / write file                             | Ask for confirmation |
| Shell command                                 | Ask for confirmation |

Rules live in `~/.config/ezra/settings.json` (user) and `<project>/.ezra/settings.json` (project), with the grammar `tool` or `tool(spec)`: an exact command or a `prefix:*` for `run_shell`, a glob relative to the project root for file tools. Deny rules win and are checked against every segment of a chained command; allow prefix rules never match commands with shell metacharacters. Confirmation offers allow once, allow for the session, allow and save to the project settings, or deny with feedback for the model. Edits outside the project root always ask.

### Knowledge base: hybrid retrieval over the lab docs

- **Sources**: `EZRA_KNOWLEDGE_PATHS` points at the docs directly (on the lab machine, a shared clone of the Lab Server docs), so the docs and the agent evolve independently. `.md` and `.typ` files are split by heading into chunks of at most 1200 characters, within embeddinggemma's 2048-token context. Typst preambles and files without headings are skipped.
- **Redaction**: values after password-like keywords are replaced with `[REDACTED]` at index time.
- **Sparse**: BM25 over character bigrams for CJK and whole words for Latin text. No tokenizer dependency; jieba's simplified-Chinese dictionary was dropped.
- **Dense**: `embeddinggemma` (Google, 308M parameters) served by Ollama through `/v1/embeddings`, so clients need no torch. It replaces `multilingual-e5-large`, which also had to load in every user's process.
- **Fusion**: min-max normalise both score lists and take 0.8 × dense + 0.2 × sparse. On the 12-query set in `evals/retrieval.py` (2026-11-27) this scores hit@1 12/12, the same as dense alone, against 5/12 for BM25. Reciprocal rank fusion scored 8/12 at any k, because it weights the much weaker BM25 ranking equally on this small corpus. Re-tune the weight with that evaluation as the docs grow.
- **Index**: one JSON file (default `~/.cache/ezra/knowledge.json`, shared path via `EZRA_KNOWLEDGE_INDEX`). It is rebuilt when the source files, the embedding model or the index version change, or when it has no vectors. A read-only shared index is rebuilt in memory if stale. If embeddings fail (model missing, GPU busy), search degrades to BM25 and the tool result says so.

## Reuse from the RAG version

The RAG version (FastAPI web UI, ChromaDB, E5 embeddings, PDF parsing, LangChain agent) has been removed; it remains in git history. The terminal agent covers chat, and `search_lab_docs` covers retrieval. Runtime dependencies are now `openai`, `rich` and `prompt-toolkit`.

## Roadmap

1. Clean up the repository and docs. (done)
2. Model backend: OpenAI-compatible client against Ollama + `gemma-4-12b-it`; verify on the laptop. (done)
3. Terminal agent client: tool loop, file and shell tools, permission prompts, settings files; early tool-calling evaluation. (done)
4. Lab knowledge index from the Lab Server docs, exposed as a retrieval tool. (done)
5. GPU lease: contract in `docs/gpu-lease.md`, client-side check, reference writer `ezra-gpu`. (done; the Lab Server `uv run` wrapper and the Gitea runner still need to call it)
6. Deploy on the lab machine: Ollama service, lease integration with `uv run`, per-user install instructions.
7. Lab guides and templates for Gitea Actions, Dockerfiles and W&B logging: write them in an untracked folder in this repository to test QA and editing behaviour, extend the knowledge base to index template files (`Dockerfile`, YAML, Python) as well as `.md` / `.typ`, then move them to `/srv/lab-docs/` on the lab machine: owned by `user`, readable by every member (home directories are not), with `EZRA_KNOWLEDGE_PATHS=/srv/lab-docs` and a shared index such as `EZRA_KNOWLEDGE_INDEX=/srv/ezra/knowledge.json` that `user` rebuilds and members only read.

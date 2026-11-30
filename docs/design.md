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

- **Inference service**: one Ollama instance per machine, run by the distribution's system service (Arch `ollama-cuda`, as the `ollama` system user), so it starts at boot without lingering. It binds to `127.0.0.1` only; Gitea job containers never talk to it directly.
- **Agent client** (`ezra`) is started by each user in their own terminal. It holds the conversation, the tool loop, permission prompts, and per-user state (input history and saved conversations) under `~/.local/state/ezra`. Tools run as that user, so Linux permissions isolate users from each other without any extra mechanism.
- **Knowledge index**: a JSON index built from the lab docs (see [Knowledge base](#knowledge-base-hybrid-retrieval-over-the-lab-docs)). The agent calls it through the `search_lab_docs` tool instead of always prepending retrieved context.

Running the whole agent centrally under `user` was rejected. Tools would execute as `user`, so they could not touch members' files without loosening permissions, and they could reach other members' files.

## Decisions

### GPU policy: idle unload, experiments take priority

The model is loaded on the first request and unloaded after 10 minutes idle (`OLLAMA_KEEP_ALIVE=10m`). Experiments always win:

1. An experiment takes a **GPU lease**: a JSON file in the sticky, tmpfs directory `/run/gpu-leases/`, live while its holder keeps an exclusive `flock` on it. The writer `gpu-lease run --vram 20G -- <cmd>` admits the experiment against the other reservations, waits until the memory is really free (Ollama models are unloaded for it), and passes the locked file to the command, so the lease lasts exactly as long as the experiment.
2. Before every model call, the agent client checks the leases against `nvidia-smi`. A model that is not loaded may load only if it fits in `min(free VRAM, total − reserved − Ollama's current use)`; otherwise the turn ends with a message naming who holds the GPU. There is no fallback to a smaller model or CPU. The embedding model follows the same rule and falls back to keyword search.
3. The model's VRAM need comes from `EZRA_MODEL_VRAM_MIB` / `EZRA_EMBEDDING_VRAM_MIB`, or is estimated as 1.2 × the weights on disk + 512 MiB. Measure the real values on the lab machine and set them.

The full contract is in [`gpu-lease.md`](gpu-lease.md). PID-based liveness (the first version) was replaced by `flock` because Gitea jobs run in containers with their own PID namespace. Experiments that skip the lease are not protected. The check lives in the client: all lab members are trusted, so a bypass is not a concern; if races between clients become a problem, the check moves into a thin proxy in front of Ollama. Without the lease directory (development laptops), no checks run.

### Inference engine: Ollama

Ollama has built-in idle unloading (`keep_alive`) and parallel slots (`OLLAMA_NUM_PARALLEL`), which match the GPU policy directly, and it pulls GGUF files straight from Hugging Face. The client only speaks the OpenAI-compatible API (`/v1/chat/completions`), so it can switch to llama.cpp server or vLLM later by changing the endpoint.

### Model: `unsloth/gemma-4-12b-it-GGUF`

Pulled from Hugging Face through Ollama. Each machine builds a model named `ezra` from its Modelfile in `deploy/ollama/`, which fixes the quant and the context length; the client's default `EZRA_MODEL` is `ezra` everywhere.

| Machine                    | Modelfile       | Quant    | Size    | Context | Notes                                                      |
| -------------------------- | --------------- | -------- | ------- | ------- | ---------------------------------------------------------- |
| Lab, RTX 5090 (32 GB)      | `Modelfile.lab` | `Q8_0`   | 12.7 GB | 32k     | Leaves room for KV cache of several parallel slots         |
| Laptop, GTX 1650 Ti (4 GB) | `Modelfile.dev` | `Q4_K_M` | 7.1 GB  | 16k     | Partially offloaded to CPU; slow, but same model behaviour |

The context length must be set in the Modelfile: Ollama sizes its default context by VRAM (4k on the laptop) and silently truncates the oldest messages beyond it, and its `/v1` endpoint ignores `options.num_ctx`. Tool-calling reliability of the 12B model is the main risk; the agent loop needs a small tool-calling evaluation early on, and the model may be revisited based on it.

Tool-calling evaluation (`evals/tool_calling.py`, laptop, `Modelfile.dev`, 2026-11-27): 9/9 cases pass. These cover locating a definition, reading a config value, a single edit, an edit whose target string is not unique, creating and running a script, fixing a bug until a test passes, a rename across files, honouring a denied delete, and answering from the lab docs without leaking a redacted password. In the non-unique edit case the model hit two `edit_file` errors and recovered by adding context, which is the intended behaviour. Each case takes 1 to 2.5 minutes on the laptop because most layers run on the CPU; on the lab machine (RTX 5090, `Modelfile.lab`, 2026-11-29) all 10 cases pass, including `gpu_status_qa`.

### Agent framework: custom tool loop

A small loop over the OpenAI-compatible API with tool calls, written in-house. A coding agent needs tight control over permission prompts, streaming, interruption, and context compaction, and LangChain / LangGraph abstractions get in the way of that. The LangChain dependencies are dropped once the loop replaces `basic_agent.py`.

Conversations are saved after every turn as JSON without the system prompt, which is rebuilt on resume. Compaction is triggered before a model call once the history reaches 75% of the context window, measured from the usage the backend reports for the previous reply plus an estimate for the messages added since (about four ASCII characters or one CJK character per token). Earlier turns are replaced by a model-written summary; the current turn is never summarized, because the model is still working from it, and only its already used tool results are clipped. Each new tool result is capped at a quarter of the window, since a result the model has not seen yet cannot be summarized away. A small model loses track of a task summarized mid-turn: in a test with a 2k window it summarized the file it had just read and then asked what the task was. `/compact` summarizes everything between turns.

### Permission model: Claude Code style

| Tool class                                    | Default              |
| --------------------------------------------- | -------------------- |
| Read file, list / search files, lab knowledge | Run without asking   |
| Edit / write file                             | Ask for confirmation |
| Shell command                                 | Ask for confirmation |

Rules live in `~/.config/ezra/settings.json` (user) and `<project>/.ezra/settings.json` (project), with the grammar `tool` or `tool(spec)`: an exact command or a `prefix:*` for `run_shell`, a glob relative to the project root for file tools. Deny rules win and are checked against every simple command, including those inside substitutions, subshells and `bash -c` (also `-lc` and similar), both as written and with the program's directory removed; after a `sudo`/`env`/`VAR=` prefix every later word is also tried as the start of the command. Allow prefix rules never match commands with shell metacharacters. Project allow rules apply only once the user trusts that exact file (by hash, in `~/.config/ezra/trusted.json`), so a cloned repository cannot approve its own commands. Confirmation offers allow once, allow for the session, allow and save to the project settings, or deny with feedback for the model. Edits outside the project root always ask.

### Knowledge base: hybrid retrieval over the lab docs

- **Sources**: `EZRA_KNOWLEDGE_PATHS` points at the docs directly (on the lab machine, a shared clone of the Lab Server docs), so the docs and the agent evolve independently. `.md` and `.typ` files are split by heading into chunks of at most 1200 characters, within embeddinggemma's 2048-token context. Typst preambles and files without headings are skipped. Templates (`.yaml`, `.yml`, `.py`, `.toml`, `Dockerfile`) have no headings, so each file is one section titled `<folder>/<name>`, split only by length. Values after password-like keywords are redacted unless they start with `$`, which marks a reference such as `${{ secrets.WANDB_API_KEY }}` rather than a secret.
- **Substitution**: `${VAR}` placeholders for `lab.env` keys (and the derived `GITEA_URL`, `WANDB_URL`, `STATUS_URL`) are replaced at index time, so an address change means editing `lab.env`, not the docs. The `lab.env` values are part of the index fingerprint.
- **Redaction**: values after password-like keywords are replaced with `[REDACTED]` at index time, after substitution.
- **Sparse**: BM25 over character bigrams for CJK and whole words for Latin text. No tokenizer dependency; jieba's simplified-Chinese dictionary was dropped.
- **Dense**: `embeddinggemma` (Google, 308M parameters) served by Ollama through `/v1/embeddings`, so clients need no torch. It replaces `multilingual-e5-large`, which also had to load in every user's process.
- **Fusion**: min-max normalise both score lists and take 0.8 × dense + 0.2 × sparse. On the 12-query set in `evals/retrieval.py` (2026-11-27) this scores hit@1 12/12, the same as dense alone, against 5/12 for BM25. Reciprocal rank fusion scored 8/12 at any k, because it weights the much weaker BM25 ranking equally on this small corpus. After the Lab Server docs were reorganised (2026-11-29), the set grew to 14 queries: hybrid hit@1 13/14 (hit@3 14/14), dense 14/14, BM25 7/14. The one hybrid miss, "what is the default shell for new users", ranks `Create User` second behind `Remote Control > Setup (for new user)`, a short section whose title shares the query's words; dense alone ranks the two almost equally (1.00 against 0.99). Weights from 0.80 to 0.95 all score 13/14, only 1.00 (dense alone) reaches 14/14 and by a margin of 0.006, so the weight stays at 0.8 and the miss is accepted: `search_lab_docs` returns the top 4. On the lab machine (RTX 5090, 2026-11-29) hybrid and BM25 score the same, and dense drops to 13/14 on the same question: that 0.006 margin flips with the GPU's slightly different embeddings. With the Markdown docs tree (`server.md` plus `system/`, `tools/` and templates, 116 chunks, laptop, 2026-11-29), the set grew to 32 queries, some of which accept either the overview in `server.md` or the detailed guide: hybrid hit@1 27/32 (hit@3 31/32), dense 24/32, BM25 16/32. The misses are the default-shell question and four where a short intro chunk or a neighbouring section outranks the answer; rewording headings to fit the queries did not help, so they are left as they are. Re-tune the weight with that evaluation as the docs grow.
- **Index**: one JSON file (default `~/.cache/ezra/knowledge.json`, shared path via `EZRA_KNOWLEDGE_INDEX`). It is rebuilt when the source files, the embedding model or the index version change, or when it has no vectors. A read-only shared index is rebuilt in memory if stale. If embeddings fail (model missing, GPU busy), search degrades to BM25 and the tool result says so.

## Reuse from the RAG version

The RAG version (FastAPI web UI, ChromaDB, E5 embeddings, PDF parsing, LangChain agent) has been removed; it remains in git history. The terminal agent covers chat, and `search_lab_docs` covers retrieval. Runtime dependencies are now `openai`, `rich` and `prompt-toolkit`.

### No MCP servers

Gitea and W&B are not connected through MCP. A 12B model picks the wrong tool more often as the tool list grows, and every tool schema costs context. `run_shell` with `git` and `curl` against the Gitea API, plus the lab guides and templates in the knowledge base, covers what members need.

### Lab resource management: Actions first, leases everywhere

Real experiments go through Gitea Actions, whose runner (`capacity: 1`) is the queue; quick tests may still run directly on the host. Both take GPU leases, so members, jobs and the agent see the same picture:

- **Leases** are held with `flock` rather than tracked by PID, so they work from Gitea job containers (bind-mounted `/run/gpu-leases`), end automatically when the holder dies, and are immune to PID reuse. The writer is a stdlib-only single file (`gpu-lease`) that can be mounted into job containers.
- **`lab-status`**, a host service run as a dedicated system account `labstatus` (not `user`: the service is network-facing and `user` has sudo), serves a resource page and JSON API, samples GPU / CPU / RAM and per-process usage into SQLite, logs events, unloads Ollama models when a new lease needs the space, and removes stale leases. GPU processes without a lease are recorded as unregistered, with their reservation unknown.
- **`uv` / `python` wrappers** on the host check resources for every session (not only SSH): `GPU=20G uv run train.py` takes a lease, otherwise low resources trigger a warning and a y/N prompt (no prompt without a terminal).
- **`/etc/lab/lab.env`** is the single source for the lab address and ports (`LAB_HOST`, `GITEA_PORT`, ...). Ezra, `lab-status`, the wrappers and the knowledge base (`${VAR}` substitution at index time) read it; the few places that cannot (Gitea variables, ufw) are listed in the deployment checklist.
- **W&B in workflows**: each member stores `WANDB_API_KEY` as a user-level Gitea Actions secret (masked in logs); `WANDB_BASE_URL` is an instance-level variable.

## Roadmap

1. Clean up the repository and docs. (done)
2. Model backend: OpenAI-compatible client against Ollama + `gemma-4-12b-it`; verify on the laptop. (done)
3. Terminal agent client: tool loop, file and shell tools, permission prompts, settings files; early tool-calling evaluation. (done)
4. Lab knowledge index from the Lab Server docs, exposed as a retrieval tool. (done)
5. GPU lease, first version: contract in `docs/gpu-lease.md`, client-side check, reference writer. (done; superseded by 6A)
6. Lab resource management (see [Lab resource management](#lab-resource-management-actions-first-leases-everywhere)):
   - A. Leases on `flock`, stdlib-only `gpu-lease` writer usable inside job containers, waiting for headroom after taking the lease. (done)
   - B. `/etc/lab/lab.env` loader and template, `${VAR}` substitution in the knowledge base, `EZRA_*` lab-wide defaults. (done)
   - C. `lab-status` service: resource page, JSON API, SQLite history and event log, Ollama unloading, stale lease cleanup. (done; added after deployment: the Gitea Actions queue and a feedback box that opens Gitea issues, using an admin token in `/etc/lab/gitea-token`; an events page with a 7-day archive; disk space per member from a root timer; links; announcements managed by root; and GPU reservations, which are a courtesy that `gpu-lease` reminds about but never enforces)
   - D. `uv` / `python` wrappers on the host (`deploy/bin/lab-shim`). (done)
   - E. Ezra integration: `gpu_status` tool, page link in GPU-busy messages, system prompt guidance (training goes through Gitea Actions). When the GPU is too full for Ezra's model, the CLI explains it and prints the resource summary without the model; `/status` does the same on demand. (done)
7. (done, 2026-11-29; steps in `deploy.md`) Deploy on the lab machine, using an untracked `local/` folder in this repository for test material: Ollama system service, tmpfiles, runner mounting the lease directory, ufw, `lab.env`, per-user install, an end-to-end Gitea Actions run with W&B (secrets + variable), measured VRAM needs, and an IP change checklist.
8. (in progress) Lab guides and templates, in the Lab Server docs repository rather than this one: everything Ezra answers from is Markdown under its `docs/` (`server.md` mirrors the Typst `main.typ`; `system/` covers the lab's resource management, host conventions, administration and hand-over; `tools/` covers Gitea Actions, git, uv, Docker in jobs, fish, Arch, SSH, tmux, PyTorch and W&B), with copyable files under `docs/templates/`. The repository is on Gitea and cloned to `/srv/lab-docs/` (owned by `user`, readable by every member), with `EZRA_KNOWLEDGE_PATHS=/srv/lab-docs/docs` and the shared index `/srv/ezra/knowledge.json` that `user` rebuilds. The knowledge base indexes template files (`.yaml`, `.yml`, `.py`, `.toml`, `Dockerfile`) whole. (docs written and indexed; template run on the lab machine and the clone in `/srv/lab-docs` pending)

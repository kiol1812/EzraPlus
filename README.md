# EzraPlus

EzraPlus is a **QA / coding agent for the Lab 708 server**. It answers questions about the lab environment (accounts, remote desktop, Gitea Actions, `uv` workflow, resource policy) and works alongside users in their own workspace, in the style of Claude Code.

> [!NOTE]
> This project started as a document-based RAG QA system (Ezra) with a web UI; it has been reworked into a terminal agent. See [`docs/design.md`](docs/design.md) for the architecture, decisions and roadmap.

## Target Environment

| Item     | Lab server                                  | Development        |
| -------- | ------------------------------------------- | ------------------ |
| OS       | Arch Linux (Hyprland local, XFCE over RDP)  | Arch Linux         |
| GPU      | NVIDIA RTX 5090 (32 GB)                     | Laptop GPU or none |
| Model    | `gemma-4-12b-it` Q8_0 via Ollama            | Same model, Q4_K_M |
| Accounts | Multiple Linux users, shared `user` account | Single user        |

## Prerequisites

- **Python 3.11+**
- **uv**
- **Ollama**, with the `ezra` model built from the Modelfile for your machine (it sets the quant and context length):
  ```shell
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M && ollama create ezra -f deploy/ollama/Modelfile.dev   # laptop
  ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0 && ollama create ezra -f deploy/ollama/Modelfile.lab     # lab server
  ollama pull embeddinggemma                                                                                    # lab docs search
  ```

## Setup

```shell
git clone git@github.com:kiol1812/EzraPlus.git
cd EzraPlus
uv sync
```

## Configuration

On the lab machine, `/etc/lab/lab.env` (template: [`deploy/lab.env.example`](deploy/lab.env.example)) is the single source for the lab address and ports, and its `EZRA_*` entries are every member's defaults, so members normally configure nothing. Your own environment variables override it; `LAB_ENV_FILE` points Ezra at another file.

The model backend is any OpenAI-compatible endpoint, configured with environment variables (fish):

```shell
set -Ux EZRA_BASE_URL "http://127.0.0.1:11434/v1"                       # default: local Ollama
set -Ux EZRA_MODEL "ezra"                                               # default: ezra
set -Ux EZRA_KNOWLEDGE_PATHS "$HOME/Documents/typst_playground/server"  # lab docs; unset disables search_lab_docs
```

`-Ux` sets a universal, exported variable that persists across shell restarts; use `-gx` for the current session only. Also read:

| Variable                  | Default                        | Meaning                                                      |
| ------------------------- | ------------------------------ | ------------------------------------------------------------ |
| `EZRA_API_KEY`            | `ollama`                       | API key for the endpoint                                     |
| `EZRA_TEMPERATURE`        | `0`                            | Sampling temperature                                         |
| `EZRA_CONTEXT_TOKENS`     | the model's `num_ctx`, or 4096 | Context window used to decide when to compact                |
| `EZRA_EMBEDDING_MODEL`    | `embeddinggemma`               | Embedding model for lab docs search                          |
| `EZRA_KNOWLEDGE_INDEX`    | `~/.cache/ezra/knowledge.json` | Index file; point it at a shared path in the lab             |
| `EZRA_GPU_LEASE_DIR`      | `/run/gpu-leases`              | GPU lease directory; GPU checks are off if it does not exist |
| `EZRA_STATUS_URL`         | `STATUS_URL` from `lab.env`    | lab-status page used by `gpu_status` and GPU-busy messages   |
| `EZRA_MODEL_VRAM_MIB`     | estimated from the model size  | VRAM the chat model needs when loaded                        |
| `EZRA_EMBEDDING_VRAM_MIB` | estimated from the model size  | VRAM the embedding model needs when loaded                   |

`EZRA_KNOWLEDGE_PATHS` takes files or directories separated by `:`. `.md` and `.typ` files are split by heading; Typst files without headings (templates, packages, slides) are skipped. Template files (`.yaml`, `.yml`, `.py`, `.toml`, `Dockerfile`) are indexed whole, titled `<folder>/<name>`, so Ezra can quote them.

Check that the backend works (plain reply, streaming, tool call):

```shell
uv run python -m ezra.llm
```

## Usage

Start the terminal agent in the directory you want to work in:

```shell
uv run ezra                 # interactive; /clear starts over, /compact summarizes, /status shows GPU use, /exit (or exit) quits, Esc+Enter inserts a newline
uv run ezra -p "question"   # one prompt, then exit
uv run ezra -c              # continue the most recent conversation in this directory (also with -p)
uv run ezra --resume        # list this directory's conversations; --resume <id> continues one
```

Every conversation is saved after each turn to `~/.local/state/ezra/sessions/<id>.json` (readable only by you, since it holds file contents and command output). `/clear` starts a new one and prints the id of the old one. A resumed conversation gets a fresh system prompt, so the date and working directory are current.

When the conversation fills three quarters of the context window, Ezra summarizes the earlier turns with the model and keeps the current turn as it is, shortening only tool results it has already used. A single tool result is shortened to a quarter of the window. `/compact` summarizes the whole conversation by hand. The window size comes from the `num_ctx` of the Ollama model (`EZRA_CONTEXT_TOKENS` overrides it); without compaction Ollama would silently drop the oldest messages.

Tools and permissions:

| Tool                              | Default                    |
| --------------------------------- | -------------------------- |
| `read_file`, `list_files`, `grep` | Runs without asking        |
| `search_lab_docs`                 | Runs without asking        |
| `gpu_status`                      | Runs without asking        |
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
- Project allow rules apply only after you trust that file: on the first start, and whenever the file changes, Ezra lists them and asks. A cloned repository therefore cannot approve its own commands. Rules you save with `p` are trusted automatically. Accepted files are recorded by hash in `~/.config/ezra/trusted.json`; project deny rules always apply.
- Deny rules win and block the call without asking, including commands nested in a chain, a substitution or `bash -c`. They match words, not intent, so deny a whole program (`run_shell(rm:*)`) rather than one way of calling it.
- Allow prefix rules never match commands containing `;`, `&`, `|`, `$`, backticks, parentheses or redirections, so `git status && rm -rf ~` does not slip through `git status:*`.

Input history and saved conversations are kept in `~/.local/state/ezra/`.

### Lab documentation search

`search_lab_docs` combines BM25 over character bigrams with embeddinggemma vectors (0.8 dense, 0.2 keyword after normalising each). The index is rebuilt automatically when a source file changes or the embedding model changes; `uv run ezra --index` rebuilds it by hand. If the embedding model is unavailable, search falls back to keywords only and says so.

Lab docs may use `${LAB_HOST}`, `${GITEA_URL}`, `${WANDB_URL}`, `${STATUS_URL}` or any other `lab.env` key; they are replaced at index time, and the index is rebuilt when `lab.env` changes. Other `${...}` text, such as `${{ inputs.epochs }}` in workflows, is left alone.

Values after password-like keywords (`密碼：`, `password=`, `token:`, `api key:` ...) are replaced with `[REDACTED]` before indexing. This is a safety net; keep secrets out of the docs in the first place.

### GPU leases

On the lab machine, experiments reserve GPU memory with a lease, and Ezra will not load its model into memory an experiment has reserved; it tells you who holds the GPU instead. See [`docs/gpu-lease.md`](docs/gpu-lease.md).

```shell
gpu-lease run --vram 20G -- uv run train.py   # run an experiment under a 20 GiB lease
gpu-lease status                              # GPU memory and live leases
```

### `uv` and `python` on the lab machine

`deploy/bin/lab-shim` is installed in `/usr/local/bin` as `uv`, `python` and `python3`, ahead of the real programs in `PATH`. It only looks at experiments, `uv run` and Python running a `.py` file or `-m` module; everything else passes straight through.

```shell
GPU=20G uv run train.py      # run under a 20 GiB GPU lease; nested uv / python calls inside it are not checked again
uv run train.py              # warns when free GPU memory (after leases), CPU or RAM is short; asks y/N in a terminal
LAB_SKIP_CHECK=1 uv run ...  # skip the check
```

Without a terminal (for example Ezra's `run_shell`), the warning is printed and the command runs. The thresholds are `SAFE_MIN_FREE_VRAM_MIB`, `SAFE_MAX_CPU_PERCENT` and `SAFE_MIN_FREE_RAM_MIB` in `lab.env`. A `uv` installed in `~/.local/bin` comes before `/usr/local/bin` in `PATH` and bypasses the wrapper, so members should use the system `uv`.

### Resource status page

`lab-status` runs on the lab machine as a system service (account `labstatus`) and serves a page at `${STATUS_URL}` (port `STATUS_PORT`, default 8090):

- GPU memory, utilisation, temperature and power; host CPU, RAM and swap.
- Live leases, every process using the GPU, and processes using at least about one CPU core or 4 GiB of RAM. Each process is **registered** (covered by a lease), **Ollama** (the agent's models), or **unregistered** (no lease; its reservation is unknown).
- History charts, per-person usage for the last 7 days (memory-time used and, for leases, reserved), and an event log (leases starting and ending, leases using more VRAM than they reserved, unregistered GPU or CPU use, Ollama models unloaded, stale leases removed), kept for 30 days in SQLite.

Ezra's `gpu_status` tool reads `/api/status` (falling back to `nvidia-smi` and the leases when the service is down), so members can simply ask Ezra who is on the GPU or whether a run fits; answers link to the page. Counting Ollama's memory as free for a new experiment matters here: Ezra's own model is loaded while it answers, and is unloaded when an experiment takes a lease.

When experiments leave no room for Ezra's model, Ezra cannot answer at all. It then says so and prints the same resource summary without the model, and `/status` shows it at any time. The tool and the lab guidance in Ezra's system prompt (training goes through Gitea Actions, short tests use `GPU=`) appear only where the lab resource system exists.

It also keeps the lease directory tidy and unloads Ollama models when they sit in memory that leases have reserved, which job containers cannot do themselves. JSON is available at `/api/status`, `/api/history?hours=`, `/api/events?limit=&offset=&kind=&archived=1` and `/api/usage?days=`. `/api/reservations` lists GPU bookings (members add them on the page; `gpu-lease` reminds whoever takes a lease during someone else's booking, and Ezra warns at the start of a turn when a booking within 30 minutes would leave no room for its model), and `sudo lab-status announce` puts an announcement at the top of the page. `/api/storage` serves the disk space that the root timer `lab-storage` measures (`lab-status storage-scan`). The main page lists the last 5 events; `/events` pages through all of them. Events older than 7 days move to an archive, and everything is deleted after 30 days.

```shell
lab-status serve --port 8090          # what the service runs
lab-status snapshot                   # print the current state as JSON
```

### Evaluations

```shell
uv run python evals/tool_calling.py   # agent tasks in throwaway directories (-k to filter, --json to save)
uv run python evals/retrieval.py      # lab docs retrieval quality; needs EZRA_KNOWLEDGE_PATHS
```

## Project Layout

```
deploy/ollama/      Modelfiles that build the `ezra` model per machine
deploy/tmpfiles.d/  Creates the shared /run/gpu-leases directory
deploy/sysusers.d/  Creates the labstatus system account
deploy/systemd/     lab-status service unit, lab-storage timer
deploy/bin/         lab-shim (the uv / python wrapper), lab-adduser and lab-setup (new members), lab-check (after updates)
deploy/fish/        Login message for fish (announcements, GPU, reservations)
deploy/profile.d/   The same login message for bash
src/ezra/
  cli.py            Terminal UI (rich + prompt_toolkit), `ezra` entry point
  agent/            Tool loop, system prompt, permissions, settings, tools
  knowledge/        Lab docs parsing, redaction, hybrid retrieval index
  gpu/              GPU leases (`gpu-lease`, stdlib only), VRAM checks for Ezra
  labstatus/        `lab-status` service: collector, SQLite history, web page
  llm/              OpenAI-compatible client, env config, smoke test
evals/              Tool-calling and retrieval evaluations
docs/design.md      Target architecture, constraints, roadmap
docs/gpu-lease.md   GPU lease contract shared with the Lab Server project
docs/deploy.md      Step-by-step deployment on the lab machine, evaluations
```

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Setting up the lab machine is described step by step in [`docs/deploy.md`](docs/deploy.md), including how to run and read the evaluations.

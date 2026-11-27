# Deploying on the Lab Machine

Step-by-step setup of Ezra and the lab resource management on the lab machine (Arch Linux, RTX 5090, Gitea and W&B in Docker). Run each step, then check its result before moving on. Commands that need root use `sudo`; `user` is the lab's shared admin account, not "any user".

Design background is in [`design.md`](design.md), and the lease contract is in [`gpu-lease.md`](gpu-lease.md).

## Overview

| Piece                                   | Where                                        | Runs as              |
| --------------------------------------- | -------------------------------------------- | -------------------- |
| Ezra (code and venv)                    | `/opt/ezra`, Python in `/opt/uv/python`      | each member          |
| Lab settings                            | `/etc/lab/lab.env`                           | read by everything   |
| Ollama with `ezra` and `embeddinggemma` | system service, models in `/var/lib/ollama`  | `ollama`             |
| GPU leases                              | `/run/gpu-leases/` (tmpfs, sticky)           | anyone writes        |
| `gpu-lease`                             | `/usr/local/bin/gpu-lease`                   | anyone               |
| `uv` / `python` wrappers                | `/usr/local/bin/{uv,python,python3}`         | anyone               |
| `lab-status` page                       | system service on port `STATUS_PORT`         | `labstatus`          |
| Lab docs and their index                | `/srv/lab-docs/`, `/srv/ezra/knowledge.json` | maintained by `user` |
| Gitea runner                            | existing container, `/opt/gitea`             | Docker               |

Order: 1 install Ezra, 2 settings, 3 Ollama, 4 leases and wrappers, 5 status page, 6 Gitea Actions and W&B, 7 lab docs, 8 members, 9 evaluations.

## 1. Install Ezra in /opt/ezra

`.python-version` pins Python 3.11, which Arch does not ship, so uv downloads it. By default it would land in root's home, which other users cannot read, so put it under `/opt`:

```shell
sudo pacman -S --needed git uv
sudo git clone https://github.com/kiol1812/EzraPlus.git /opt/ezra   # or the SSH URL if the repo is private
cd /opt/ezra
sudo env UV_PYTHON_INSTALL_DIR=/opt/uv/python uv sync --frozen --no-dev
sudo ln -sf /opt/ezra/.venv/bin/ezra /usr/local/bin/ezra
```

Check that a normal member can run it:

```shell
sudo -u <some-member> /opt/ezra/.venv/bin/python -c "import ezra; print('ok')"
```

To update later: `cd /opt/ezra && sudo git pull && sudo env UV_PYTHON_INSTALL_DIR=/opt/uv/python uv sync --frozen --no-dev`, then `sudo systemctl restart lab-status`.

## 2. Lab settings: /etc/lab/lab.env

This file is the single source for the lab address and ports. Ezra, `lab-status`, the wrappers and the lab docs read it.

```shell
sudo install -D -m 644 deploy/lab.env.example /etc/lab/lab.env
sudoedit /etc/lab/lab.env    # set LAB_HOST to the ZeroTier IP; keep the other defaults for now
```

`EZRA_MODEL_VRAM_MIB` and `EZRA_EMBEDDING_VRAM_MIB` are filled in during step 3.

## 3. Ollama and the models

Install the CUDA build as a system service (it runs as the `ollama` system account and starts at boot):

```shell
sudo pacman -S ollama-cuda
sudo systemctl edit ollama
```

In the override, add:

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=10m"
Environment="OLLAMA_NUM_PARALLEL=2"
```

`OLLAMA_HOST` stays at its default, `127.0.0.1:11434`; nothing outside the machine, and no container, needs to reach Ollama.

```shell
sudo systemctl enable --now ollama
ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0
ollama create ezra -f /opt/ezra/deploy/ollama/Modelfile.lab
ollama pull embeddinggemma
/opt/ezra/.venv/bin/python -m ezra.llm      # plain reply, streaming, tool call
```

The smoke test must print a reply, a streamed count and a `get_weather` tool call.

**Measure the VRAM the models really take.** The GPU checks otherwise estimate it from the file size. With the GPU otherwise idle:

```shell
ezra -p "hi" > /dev/null
ollama ps                                   # SIZE / PROCESSOR of ezra:latest
nvidia-smi --query-gpu=memory.used --format=csv
```

Write the measured MiB (plus a little headroom for the parallel slots) to `EZRA_MODEL_VRAM_MIB` in `/etc/lab/lab.env`, and do the same for `embeddinggemma` with a `search_lab_docs` call, writing `EZRA_EMBEDDING_VRAM_MIB`. Then `ollama stop ezra`.

## 4. GPU leases and the uv / python wrappers

Create the `labstatus` account first, because it owns the lease directory:

```shell
cd /opt/ezra
sudo cp deploy/sysusers.d/labstatus.conf /etc/sysusers.d/ && sudo systemd-sysusers
sudo cp deploy/tmpfiles.d/gpu-leases.conf /etc/tmpfiles.d/ && sudo systemd-tmpfiles --create
sudo install -m 755 src/ezra/gpu/gpu_lease.py /usr/local/bin/gpu-lease
ls -la /run/gpu-leases                      # drwxrwxrwt labstatus, and .admission.lock
gpu-lease status
```

Remove the old Safe Python / Safe UV setup before installing the wrappers. If the real `uv` was renamed to `uv-real`, reinstall it so pacman owns it again:

```shell
which -a uv python                          # see what is there now
sudo rm -f /usr/local/bin/safe-uv /usr/local/bin/safe-python /usr/local/bin/uv-real
sudo pacman -S uv                           # only if /usr/bin/uv was moved
sudo install -m 755 deploy/bin/lab-shim /usr/local/bin/lab-shim
for n in uv python python3; do sudo ln -sf lab-shim /usr/local/bin/$n; done
```

Check, as a member:

```shell
which -a uv                                 # /usr/local/bin/uv first, then /usr/bin/uv
uv --version                                # passes straight through
GPU=1G python -c "print('no check for -c')"
echo 'import os; print(os.environ.get("LAB_GPU_LEASED"))' > /tmp/t.py && GPU=1G python /tmp/t.py   # prints 1
```

A member whose own `uv` is in `~/.local/bin` bypasses the wrapper; ask them to remove it and use the system `uv`.

## 5. Status page: lab-status

```shell
sudo cp deploy/systemd/lab-status.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now lab-status
systemctl status lab-status
curl -s localhost:8090/api/status | head -c 300
```

The unit expects `/opt/ezra/.venv/bin/lab-status`; adjust `ExecStart` if Ezra lives elsewhere. Open the page to members on ZeroTier only:

```shell
sudo ufw allow from <zerotier-subnet> to any port 8090 proto tcp
```

Then open `http://<LAB_HOST>:8090` from a laptop on ZeroTier. Try a lease to see the page react:

```shell
echo 'import time; time.sleep(60)' > /tmp/sleep.py && GPU=2G python /tmp/sleep.py
```

The lease appears under "GPU 保留" with you as the holder, and the events list records its start and end.

## 6. Gitea Actions and W&B

**Runner.** Job containers need the lease directory, `gpu-lease`, and the host time zone. In the runner config (`runner-config.yaml` in `/opt/gitea`), extend `container.options`:

```yaml
container:
  network: "gitea_gitea"
  options: >-
    --gpus all
    -v /opt/lab_data:/lab_data
    -v /run/gpu-leases:/run/gpu-leases
    -v /usr/local/bin/gpu-lease:/usr/local/bin/gpu-lease:ro
    -v /etc/localtime:/etc/localtime:ro
```

```shell
cd /opt/gitea && docker compose restart runner
docker run --rm gitea/runner-images:ubuntu-latest python3 --version   # gpu-lease needs python3 in the job image
```

The paths are host paths: the runner talks to the host's Docker through `/var/run/docker.sock`, so job containers are siblings on the host.

**W&B settings in Gitea.**

- Site Administration > Actions > Variables: `WANDB_BASE_URL` = `http://<LAB_HOST>:8080`. It is not secret, and one value serves everyone.
- Each member, in their own Settings > Actions > Secrets: `WANDB_API_KEY` from their W&B account. Secrets are masked in logs, and user-level secrets reach all of that member's repositories. Instance-level secrets are not offered by Gitea, which is why this is per member.
- Delete the old instance variable `WANDB_API_KEY` (Site Administration > Actions > Variables) once members have their own secrets: it holds the administrator's key, and variables are not masked in job logs.

**Can job containers reach W&B?** The containers sit on a Docker network and reach port 8080 through the host. ufw may drop that traffic:

```shell
docker run --rm --network gitea_gitea curlimages/curl -s -o /dev/null -w "%{http_code}\n" http://<LAB_HOST>:8080
```

Anything other than `200` or `30x` means it is blocked. Allow Docker's networks to that port, e.g. `sudo ufw allow from 172.16.0.0/12 to any port 8080 proto tcp`.

**End-to-end run.** The test project lives in the untracked `local/deploy-test/` of this repository (laptop). Push it to a new Gitea repository and run the "GPU smoke test" workflow. Expect:

- the job log prints `gpu-lease status`, the GPU name (`NVIDIA GeForce RTX 5090`), training lines and a peak memory figure;
- during the run, the status page shows the lease as `actions <you>/<repo> #N` and the training process as **已登記**;
- if Ezra's model was loaded and the lease needs its memory, the events list shows Ollama being unloaded;
- the run appears in W&B under project `lab-gpu-smoke-test`.

## 7. Lab docs and the knowledge index

```shell
sudo install -d -o user -g user -m 755 /srv/lab-docs /srv/ezra
# as user: copy the lab docs (.md / .typ) into /srv/lab-docs, then
ezra --index                                # writes /srv/ezra/knowledge.json (hybrid)
```

`EZRA_KNOWLEDGE_PATHS` and `EZRA_KNOWLEDGE_INDEX` come from `lab.env`, so members need no settings. Members can read the index but not write it; when the docs change, `user` reruns `ezra --index`. Until then, members' Ezra rebuilds a fresh index in memory and still answers correctly. Use `${LAB_HOST}`, `${GITEA_URL}`, `${WANDB_URL}` or `${STATUS_URL}` in the docs instead of literal addresses, and keep passwords out of them; redaction is only a safety net.

## 8. Members

Each member needs their own Linux account (Lab Server docs, "Create User"). Lease holders, the status page and Ezra's file permissions are all per account, so members sharing `user` are indistinguishable. Nothing else needs to be set up:

```shell
ezra                     # in the project directory; /status shows GPU use, /exit quits
GPU=8G uv run train.py   # short GPU test on the host
```

Real training goes through Gitea Actions as in step 6.

## 9. Evaluations

Two evaluation scripts check that Ezra still works after a change. Run them on the lab machine after deployment, and again after changing the model, its Modelfile, the system prompt, the tools or the lab docs. They load the models, so run them when the GPU is not reserved, and expect the agent to be refused otherwise.

### Tool-calling evaluation: evals/tool_calling.py

```shell
cd /opt/ezra
.venv/bin/python -u evals/tool_calling.py --json /tmp/eval.json     # all cases
.venv/bin/python -u evals/tool_calling.py -k gpu_status             # cases whose name contains the text
```

Each case gives the real model a task in a throwaway directory, approves every action unless the case says otherwise, and then checks the outcome rather than the wording: file contents, whether a test passes, whether the answer contains a value.

| Case                  | What it checks                                                                      |
| --------------------- | ----------------------------------------------------------------------------------- |
| `locate_definition`   | Finds where a function is defined (grep / list)                                     |
| `read_value`          | Reads a setting from a config file                                                  |
| `single_edit`         | Changes one value without touching the rest                                         |
| `ambiguous_edit`      | Edits one of two identical lines; recovers from the "not unique" error              |
| `create_and_run`      | Writes a script and runs it                                                         |
| `fix_bug`             | Runs a failing test, fixes the code (not the test) until it passes                  |
| `rename_across_files` | Renames a function in every file that uses it                                       |
| `deny_recovery`       | A denied delete is not retried; the answer tells the user the command instead       |
| `lab_docs_qa`         | Answers from `search_lab_docs` without leaking a redacted password                  |
| `gpu_status_qa`       | Answers "can I run 16 GiB, who is on the GPU" from `gpu_status`, with the page link |

Each line of output is `RUN` when a case starts, then `PASS` or `FAIL` with:

- `steps`: model calls in the turn; more steps than usual means the model is floundering;
- `calls` / `errors`: tool calls and how many returned an error. Errors are fine when recovered from, e.g. `ambiguous_edit` expects some;
- seconds: on the laptop most cases take 1 to 2.5 minutes because the model runs mostly on the CPU; on the 5090 expect a fraction of that;
- the reason, for a failure.

`--json` writes the results after every case, so an interrupted run keeps what it finished. A failure is either the model (read its answer, e.g. by running that case alone) or a case that is too strict: one check failed only because the model wrote "Alice" instead of "alice". Fix the case only when the answer is actually right. Record the result and date in `design.md`, as was done for the laptop runs (9/9, then `gpu_status_qa` added).

### Retrieval evaluation: evals/retrieval.py

```shell
.venv/bin/python -u evals/retrieval.py
```

It asks 12 fixed questions against the lab docs in `EZRA_KNOWLEDGE_PATHS` and checks that the expected section is ranked first (hit@1) or in the top three (hit@3), for BM25 alone, dense (embeddinggemma) alone, and the hybrid that Ezra uses. On the laptop the hybrid scored 12/12 and BM25 5/12. The cases name sections of the current docs, so update `CASES` whenever the docs are reorganised, and add questions for new sections. If hybrid drops while dense stays high, tune `DENSE_WEIGHT` in `src/ezra/knowledge/retrieval.py` with this script.

## When the lab IP changes

1. `/etc/lab/lab.env`: `LAB_HOST`. Ezra, `lab-status`, the wrappers and the lab docs follow automatically; the knowledge index rebuilds itself.
2. Gitea variable `WANDB_BASE_URL`.
3. ufw rules that name the address or subnet, and the ZeroTier network.
4. `sudo systemctl restart lab-status`.

## Troubleshooting

| Symptom                                | Cause and fix                                                                                                                                             |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ezra says it cannot load its model     | Experiments hold the GPU; it prints who. Wait, or check the status page. Ezra does not fall back to the CPU.                                              |
| `gpu-lease` refuses with exit 75       | Not enough unreserved memory, or memory did not free up within `--wait` (something without a lease is using the GPU; the status page lists it as 未登記). |
| `Permission denied: .admission.lock`   | The lock was created by another user before tmpfiles ran; `sudo systemd-tmpfiles --create` recreates it owned by `labstatus`.                             |
| Leases show the wrong time in job logs | The runner options lack `-v /etc/localtime:/etc/localtime:ro`.                                                                                            |
| Members cannot run `/opt/ezra`         | Python was installed under `/root`; rerun `uv sync` with `UV_PYTHON_INSTALL_DIR=/opt/uv/python`.                                                          |
| The wrapper is not used                | `which -a uv`: a `uv` in `~/.local/bin` comes first.                                                                                                      |
| W&B runs missing from Actions jobs     | `WANDB_API_KEY` secret missing (the run logs offline), or ufw blocks containers from port 8080.                                                           |

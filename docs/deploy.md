# Deploying on the Lab Machine

Step-by-step setup of Ezra and the lab resource management on the lab machine (Arch Linux, RTX 5090, Gitea and W&B in Docker). Run each step, then check its result before moving on. Commands that need root use `sudo`; `user` is the lab's shared admin account, not "any user".

The commands work in both bash and fish (the lab accounts default to fish). Paths such as `deploy/...` are relative to `/opt/ezra`, so run them from there. Over SSH, run the long steps (`uv sync`, model downloads) inside `tmux`.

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
# First push every commit from the development laptop: the lab clones from the remote.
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

To update later:

```shell
cd /opt/ezra
sudo git pull
sudo env UV_PYTHON_INSTALL_DIR=/opt/uv/python uv sync --frozen --no-dev
sudo systemctl restart lab-status
sudo lab-check
```

`git pull` does not touch the copies installed outside `/opt/ezra`, so reinstall the ones that changed (`git diff --stat ORIG_HEAD` lists them): `src/ezra/gpu/gpu_lease.py` to `/usr/local/bin/gpu-lease`, which job containers also mount, `deploy/bin/lab-shim`, `lab-setup` and `lab-adduser` as in steps 4 and 8, and `lab-check` as below.

`lab-check` first compares the system with the checkout: every installed copy, the `uv`/`python`/`ezra` links, whether the checkout is behind or ahead of its remote (`--no-fetch` skips that), whether the environment matches `uv.lock`, whether `lab-status` was restarted after the last update, the lease directory, and reservations left without a time. Then it checks that things work: `nvidia-smi`, Ollama and the `ezra` and embedding models, a lab-status snapshot younger than a minute that includes the GPU, Gitea and W&B answering, the last storage scan, disk usage below 90%, and whether Ezra would use the knowledge index as it is. Settings come from Ezra's own code, so they follow the same rules: the caller's environment first, then `lab.env`. `lab-check --health` runs only the second part, needs no root and does not fetch, so it also suits a quick look when something seems wrong. It exits 1 when something needs attention. Install it once the deployment is complete (before that it reports the later steps as missing): `sudo install -m 755 deploy/bin/lab-check /usr/local/sbin/lab-check`.

What `lab-check` does not cover, and how to check it by hand:

- **The Actions runner.** Its container name differs between machines, so `lab-check` leaves it out. The container must be `Up`, its log must not repeat connection errors, and Gitea's runner page must list it as idle or active rather than offline:

  ```shell
  sudo docker ps --filter name=runner --format '{{.Names}}  {{.Status}}'
  sudo docker logs --tail 20 gitea-runner-1
  ```

  The runner page is `<GITEA_URL>/-/admin/actions/runners`, also linked under 相關連結 on the status page. Rerunning a job in `user708/deploy-test` checks the whole path, including the mounts from step 6.

- **Ezra answering.** That loads the model onto the GPU, so do it only when no experiment holds a lease. As a member, from any directory:

  ```shell
  ezra -p "目前 GPU 的使用狀況如何？"    # calls gpu_status; the answer includes the status page address
  ezra -p "<a question the lab docs answer>"   # calls search_lab_docs and quotes the docs
  ```

  If the model cannot load, Ezra says which leases hold the GPU instead. `/status` in an interactive `ezra` shows the same summary without the model. For a full check, run the evaluations in step 9.

- **Taking a GPU lease.** `lab-check` only checks the lease directory. The member check at the end of step 4 (`GPU=1G python /tmp/t.py`) takes a real lease and must list it.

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

The editor shows the original unit at the bottom, commented out, for reference only. Write the override in the empty area between the two `###` lines at the top; only that part is saved, to `/etc/systemd/system/ollama.service.d/override.conf`:

```ini
[Service]
Environment="OLLAMA_KEEP_ALIVE=10m"
Environment="OLLAMA_NUM_PARALLEL=2"
```

`OLLAMA_HOST` stays at its default, `127.0.0.1:11434`; nothing outside the machine, and no container, needs to reach Ollama.

```shell
systemctl show ollama -p Environment          # must list OLLAMA_KEEP_ALIVE=10m OLLAMA_NUM_PARALLEL=2
sudo systemctl enable --now ollama            # or restart, if it was already running
ollama pull hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0
ollama create ezra -f /opt/ezra/deploy/ollama/Modelfile.lab
ollama pull embeddinggemma
/opt/ezra/.venv/bin/python -m ezra.llm      # plain reply, streaming, tool call
```

The smoke test must print a reply, a streamed count and a `get_weather` tool call.

**Measure the VRAM the models really take.** The GPU checks otherwise estimate it from the file size. With the GPU otherwise idle, compare the used memory before and after loading each model:

```shell
ollama stop ezra; ollama stop embeddinggemma
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits      # baseline
curl -s localhost:11434/api/generate -d '{"model":"ezra","prompt":"hi","stream":false}' > /dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits      # with ezra
ollama stop ezra
curl -s localhost:11434/api/embed -d '{"model":"embeddinggemma","input":"test"}' > /dev/null
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits      # with embeddinggemma
ollama stop embeddinggemma
```

Each difference from the baseline, plus about 5%, goes into `/etc/lab/lab.env` as `EZRA_MODEL_VRAM_MIB` and `EZRA_EMBEDDING_VRAM_MIB`. With `OLLAMA_NUM_PARALLEL=2`, the KV cache for both slots is allocated at load time, so the measurement already includes it. On the RTX 5090 with `Modelfile.lab` this came to `EZRA_MODEL_VRAM_MIB=17400` and `EZRA_EMBEDDING_VRAM_MIB=1850`.

## 4. GPU leases and the uv / python wrappers

Create the `labstatus` account first, because it owns the lease directory; tmpfiles skips the directory when the account does not exist yet. `install -D` also creates `/etc/sysusers.d`, which Arch does not always have:

```shell
cd /opt/ezra
sudo install -D -m 644 deploy/sysusers.d/labstatus.conf /etc/sysusers.d/labstatus.conf
sudo systemd-sysusers
id labstatus                                # must exist before the next line
sudo install -D -m 644 deploy/tmpfiles.d/gpu-leases.conf /etc/tmpfiles.d/gpu-leases.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/gpu-leases.conf
sudo install -m 755 src/ezra/gpu/gpu_lease.py /usr/local/bin/gpu-lease
ls -la /run/gpu-leases                      # drwxrwxrwt labstatus, and .admission.lock
gpu-lease status
gpu-lease free                              # prints a number; "invalid choice" means an old checkout
```

Remove the old Safe Python / Safe UV setup before installing the wrappers. If the real `uv` was renamed to `uv-real`, reinstall it so pacman owns it again:

```shell
which -a uv python                          # see what is there now
sudo rm -f /usr/local/bin/safe-uv /usr/local/bin/safe-python /usr/local/bin/uv-real
sudo pacman -S uv                           # only if /usr/bin/uv was moved
sudo install -m 755 deploy/bin/lab-shim /usr/local/bin/lab-shim
sudo ln -sf lab-shim /usr/local/bin/uv
sudo ln -sf lab-shim /usr/local/bin/python
sudo ln -sf lab-shim /usr/local/bin/python3
```

Check, as a member:

```shell
which -a uv                                 # /usr/local/bin/uv first, then /usr/bin/uv
uv --version                                # passes straight through
GPU=1G python -c "print('no check for -c')"
echo 'import subprocess; print(subprocess.run(["gpu-lease", "status"], capture_output=True, text=True).stdout)' > /tmp/t.py
GPU=1G python /tmp/t.py                     # lists your 1.0 GiB lease
```

The last command must list a lease held by you and must not print `running without a GPU lease`; that message means `gpu-lease` or `/run/gpu-leases` is missing.

A member whose own `uv` is in `~/.local/bin` bypasses the wrapper; ask them to remove it and use the system `uv`.

## 5. Status page: lab-status

```shell
sudo install -D -m 644 deploy/systemd/lab-status.service /etc/systemd/system/lab-status.service
sudo systemctl daemon-reload && sudo systemctl enable --now lab-status
```

Wait a few seconds; the first snapshot takes about a second, so an immediate `curl` may print nothing.

```shell
systemctl status lab-status --no-pager      # active (running), main process python
journalctl -u lab-status -n 20 --no-pager   # "lab-status: serving on http://0.0.0.0:8090"
curl -s localhost:8090/api/status | head -c 300
readlink -f /opt/ezra/.venv/bin/python      # under /opt/uv/python; under /root the unit cannot start (ProtectHome)
```

The unit expects `/opt/ezra/.venv/bin/lab-status`; adjust `ExecStart` only if Ezra lives elsewhere. Open the page to members on ZeroTier only:

```shell
ip -4 -brief addr | grep zt                 # the ZeroTier interface and its subnet, e.g. 10.62.89.56/24
sudo ufw allow from <zerotier-subnet> to any port 8090 proto tcp     # e.g. 10.62.89.0/24
```

Then open `http://<LAB_HOST>:8090` from a laptop on ZeroTier. Try a lease to see the page react:

```shell
echo 'import time; time.sleep(60)' > /tmp/sleep.py && GPU=2G python /tmp/sleep.py
```

The lease appears under "GPU 保留" with you as the holder, and the events list records its start and end.

**Announcements and GPU reservations.** Announcements live in `/etc/lab/announcements.json`, so only root can change them; the page shows the current ones at the top, and Ezra's `gpu_status` and `/status` repeat them:

```shell
sudo /opt/ezra/.venv/bin/lab-status announce "週六 9:00 至 12:00 停機維護" --until "2026-12-06 12:00" --level warn
sudo /opt/ezra/.venv/bin/lab-status announce --list
sudo /opt/ezra/.venv/bin/lab-status announce --remove 1     # or --clear
```

Members book GPU time on the page (up to 7 days per slot, at most 30 days ahead; overlapping bookings may not add up to more than the GPU). Bookings are a courtesy and never block a lease. Only the browser that made a booking can cancel it; an administrator can remove any, running as `labstatus` so the database stays owned by the service:

```shell
sudo -u labstatus /opt/ezra/.venv/bin/lab-status reservations             # list
sudo -u labstatus /opt/ezra/.venv/bin/lab-status reservations --remove 3
```

The service writes the current and imminent bookings to `/run/gpu-leases/.reservations`, where `gpu-lease` (also inside job containers) reads them and prints a reminder when someone takes a lease during another person's booking. After updating, reinstall the host copy: `sudo install -m 755 src/ezra/gpu/gpu_lease.py /usr/local/bin/gpu-lease`.

**Disk space.** Members' home directories are private and the service runs with `ProtectHome=yes`, so a root timer measures disk space and the page only reads the result (`/var/lib/labstatus/storage.json`): filesystems every 10 minutes, each member's home and `/opt/lab_data/<name>` with `du` at most once an hour, at idle priority.

```shell
sudo install -m 644 deploy/systemd/lab-storage.service deploy/systemd/lab-storage.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now lab-storage.timer
sudo systemctl start lab-storage.service    # first measurement now; a large /home takes a few minutes
systemctl list-timers lab-storage.timer --no-pager
```

**Actions queue and feedback box.** Both need a Gitea token from a site administrator account: Gitea > Settings > Applications > Generate New Token, with the scopes `read:admin` (the Actions runs of every repository), `write:issue` and `read:repository` (feedback becomes an issue in the lab docs repository). Store it where only the service can read it, and name the repository in `lab.env`:

```shell
sudo install -m 640 -o root -g labstatus /dev/null /etc/lab/gitea-token
sudoedit /etc/lab/gitea-token                       # paste the token, nothing else
echo 'LAB_FEEDBACK_REPO=user708/server-docs' | sudo tee -a /etc/lab/lab.env
sudo systemctl restart lab-status
sudo -u labstatus /opt/ezra/.venv/bin/lab-status gitea-check
```

`gitea-check` must report the queue and the repository as `ok`. A forked repository starts with issues turned off: Gitea still accepts new issues through the API, but their pages answer 404, so enable issues in the repository's Settings > Advanced Settings first (`gitea-check` reports this). Without the token the page says the queue is not set up and hides the form; the rest of the page works as before. The page's "相關連結" section lists Gitea, W&B, the lab docs repository and its issues, the example repositories in `LAB_EXAMPLE_REPOS`, and operations links: the Gitea admin and runner pages plus `LAB_OPS_LINKS`. Both lists are comma-separated `[label=]target`, where a target is a full URL or a path on the lab's Gitea, with no spaces (see `deploy/lab.env.example`). Feedback is kept in the history database and opened as an issue right away, or retried every 30 seconds while Gitea is unreachable. Each address may send five per hour.

## 6. Gitea Actions and W&B

**Runner.** Job containers need the lease directory, `gpu-lease`, and the host time zone. Find the config file the runner really reads, then extend `container.options` **and** `container.valid_volumes` in it. The runner silently drops every `-v` in `options` that is not in `valid_volumes`, and its default `valid_volumes: []` drops them all (including `/opt/lab_data`):

```shell
sudo docker inspect gitea-runner-1 --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'   # the file mounted at /config.yaml
```

```yaml
container:
  network: "gitea_gitea"
  options: >-
    --gpus all
    -v /opt/lab_data:/lab_data
    -v /run/gpu-leases:/run/gpu-leases
    -v /usr/local/bin/gpu-lease:/usr/local/bin/gpu-lease:ro
    -v /etc/localtime:/etc/localtime:ro
  valid_volumes:
    - /opt/lab_data
    - /run/gpu-leases
    - /usr/local/bin/gpu-lease
    - /etc/localtime
```

```shell
cd /opt/gitea && sudo docker compose restart runner
sudo docker exec gitea-runner-1 cat /config.yaml | grep -A5 '^  valid_volumes'      # the four paths
sudo docker run --rm gitea/runner-images:ubuntu-latest python3 --version            # gpu-lease needs python3 in the job image
```

`force_pull: true` in the same section pulls the job image before every job (tens of seconds); set it to `false` to skip that, at the cost of pulling image updates by hand.

The paths are host paths: the runner talks to the host's Docker through `/var/run/docker.sock`, so job containers are siblings on the host.

**W&B.** Self-hosted W&B has no public sign-up: the administrator account is created on first visit to port 8080 and adds the other users. Keep its email and password in a password manager. If they are lost, the `local password` tool inside the container only works on old releases that keep users in htpasswd; recreating the instance (`docker compose down`, remove its data volume, `up -d`) works but deletes every run.

**W&B settings in Gitea.**

- Site Administration > Actions > Variables: `WANDB_BASE_URL` = `http://<LAB_HOST>:8080`. It is not secret, and one value serves everyone.
- Each member, in their own Settings > Actions > Secrets: `WANDB_API_KEY` from their W&B account. Secrets are masked in logs, and user-level secrets reach all of that member's repositories. Instance-level secrets are not offered by Gitea, which is why this is per member.
- Delete the old instance variable `WANDB_API_KEY` (Site Administration > Actions > Variables) once members have their own secrets: it holds the administrator's key, and variables are not masked in job logs.
- A missing variable reaches the job as an empty string, and wandb rejects an empty `WANDB_BASE_URL`; the test project and the workshop log offline in that case and say which setting is missing.

**Can job containers reach W&B?** The containers sit on a Docker network and reach port 8080 through the host. ufw may drop that traffic:

```shell
docker run --rm --network gitea_gitea curlimages/curl -s -o /dev/null -w "%{http_code}\n" http://<LAB_HOST>:8080
```

Anything other than `200` or `30x` means it is blocked. Allow Docker's networks to that port, e.g. `sudo ufw allow from 172.16.0.0/12 to any port 8080 proto tcp`.

**End-to-end run.** The test project lives in the untracked `local/deploy-test/` of this repository (laptop). Copy it, including `uv.lock` and `.gitignore`, to a new repository, push it to Gitea, and run the "GPU smoke test" workflow. `setup-uv` with caching fails without `uv.lock`. The first run downloads the CUDA build of PyTorch (2 to 3 GB). `setup-uv` saves its cache in "Post Set up uv" only when the job succeeds, so every run downloads again until one passes; after that, "Set up uv" should restore the cache. Expect:

- the job log prints `gpu-lease status`, the GPU name (`NVIDIA GeForce RTX 5090`), training lines and a peak memory figure;
- during the run, the status page shows the lease as `actions <you>/<repo> #N` and the training process as **已登記**;
- if Ezra's model was loaded and the lease needs its memory, the events list shows Ollama being unloaded;
- the run appears in W&B under project `lab-gpu-smoke-test`.

## 7. Lab docs and the knowledge index

The lab docs are a Gitea repository (the Lab Server docs, forked to the `user708` account as `user708/server-docs`); `/srv/lab-docs` is a clone of it. Only its `docs/` folder is indexed: Markdown guides, plus templates (`.yaml`, `.yml`, `.py`, `.toml`, `Dockerfile`) as whole files. The repository's `README.md` explains its layout and writing rules.

```shell
sudo install -d -o user -g user -m 755 /srv/lab-docs /srv/ezra
# as user:
git clone http://<LAB_HOST>:3000/user708/server-docs.git /srv/lab-docs
grep EZRA_KNOWLEDGE_PATHS /etc/lab/lab.env  # /srv/lab-docs/docs
ezra --index                                # writes /srv/ezra/knowledge.json (hybrid)
```

To update after a change is pushed to Gitea, as `user`: `cd /srv/lab-docs && git pull && ezra --index`.

`EZRA_KNOWLEDGE_PATHS` and `EZRA_KNOWLEDGE_INDEX` come from `lab.env`, so members need no settings. Members can read the index but not write it; when the docs change, `user` reruns `ezra --index`. Until then, members' Ezra rebuilds a fresh index in memory and still answers correctly. Use `${LAB_HOST}`, `${GITEA_URL}`, `${WANDB_URL}` or `${STATUS_URL}` in the docs instead of literal addresses, and keep passwords out of them; redaction is only a safety net.

## 8. Members

Each member needs their own Linux account. Lease holders, the status page and Ezra's file permissions are all per account, so members sharing `user` are indistinguishable. Install the two setup scripts and the login message once:

```shell
cd /opt/ezra
sudo install -m 755 deploy/bin/lab-adduser /usr/local/sbin/lab-adduser
sudo install -m 755 deploy/bin/lab-setup /usr/local/bin/lab-setup
sudo install -m 644 deploy/fish/lab-login.fish /etc/fish/conf.d/lab-login.fish
sudo install -m 644 deploy/profile.d/lab-login.sh /etc/profile.d/lab-login.sh
```

Then, for each member:

```shell
sudo lab-adduser <name>            # add --sudo for a member who may use sudo
```

It creates the account with fish and a temporary password that must be changed at the first login, the data directory `/opt/lab_data/<name>` (job containers see it as `/lab_data/<name>`) and `~/.xinitrc` for remote desktop, and prints what is left to do by hand: approve the member on ZeroTier, create the Gitea account, invite them to W&B. Files that jobs write to the data directory belong to root, because job containers run as root; members can read and delete them but not change them.

After logging in and changing the password, the member runs `lab-setup`: it sets git's name, email, default branch and an 8-hour credential cache, turns on the mouse in tmux, adds a `gls` abbreviation for `gpu-lease status` to fish, and checks that `uv` and `python` go through the wrappers, that `gpu-lease`, the data directory, `ezra` and `~/.xinitrc` are there, and that the status page answers. `lab-setup --check` only checks. Interactive logins (SSH, a terminal on the desktop) show the announcements, a GPU summary and current reservations; `set -U LAB_NO_MOTD 1` in fish (or `export LAB_NO_MOTD=1` in `~/.bashrc`) turns that off.

Members need nothing else:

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

It asks 32 fixed questions against the lab docs in `EZRA_KNOWLEDGE_PATHS` (read from `lab.env` like Ezra itself) and checks that an expected section is ranked first (hit@1) or in the top three (hit@3), for BM25 alone, dense (embeddinggemma) alone, and the hybrid that Ezra uses. A case may accept more than one section when the overview in `server.md` and a detailed guide both answer it. On the laptop, with the Markdown docs tree, the hybrid scores 27/32 (hit@3 31/32), dense 24/32 and BM25 16/32; the known misses are listed in `design.md`. The script exits with 1 when the hybrid misses a case in its top three. The cases name sections of the current docs, so update `CASES` whenever the docs are reorganised, and add questions for new sections. If hybrid drops while dense stays high, tune `DENSE_WEIGHT` in `src/ezra/knowledge/retrieval.py` with this script.

## When the lab IP changes

1. `/etc/lab/lab.env`: `LAB_HOST`. Ezra, `lab-status`, the wrappers and the lab docs follow automatically; the knowledge index rebuilds itself.
2. Gitea variable `WANDB_BASE_URL`.
3. ufw rules that name the address or subnet, and the ZeroTier network.
4. `sudo systemctl restart lab-status`.

## Troubleshooting

| Symptom                                 | Cause and fix                                                                                                                                                                                                                                                                            |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ezra says it cannot load its model      | Experiments hold the GPU; it prints who. Wait, or check the status page. Ezra does not fall back to the CPU.                                                                                                                                                                             |
| `gpu-lease` refuses with exit 75        | Not enough unreserved memory, or memory did not free up within `--wait`. If it says Ollama still has a model loaded, Ezra is finishing an answer: retry in a minute or pass a longer `--wait`. Otherwise something without a lease is using the GPU; the status page lists it as 未登記. |
| `Permission denied: .admission.lock`    | The lock was created by another user before tmpfiles ran; `sudo systemd-tmpfiles --create` recreates it owned by `labstatus`.                                                                                                                                                            |
| Leases show the wrong time in job logs  | The runner options lack `-v /etc/localtime:/etc/localtime:ro`.                                                                                                                                                                                                                           |
| Members cannot run `/opt/ezra`          | Python was installed under `/root`; rerun `uv sync` with `UV_PYTHON_INSTALL_DIR=/opt/uv/python`.                                                                                                                                                                                         |
| The wrapper is not used                 | `which -a uv`: a `uv` in `~/.local/bin` comes first.                                                                                                                                                                                                                                     |
| W&B runs missing from Actions jobs      | `WANDB_API_KEY` secret or `WANDB_BASE_URL` variable missing (the run logs offline and says which), or ufw blocks containers from port 8080.                                                                                                                                              |
| `gpu-lease: command not found` in a job | The runner config's `valid_volumes` does not list the mounted paths, or the runner was not restarted.                                                                                                                                                                                    |
| `running without a GPU lease`           | `gpu-lease` or `/run/gpu-leases` is missing on the host; see step 4.                                                                                                                                                                                                                     |
| `cannot stat 'deploy/...'`              | Not in `/opt/ezra`, or the clone predates the commit that added the file: push from the laptop, `git pull`.                                                                                                                                                                              |
| `lab-check`: `git fetch failed`         | `lab-check` fetches as root. No route to GitHub, or the repository is private and was cloned over SSH: `sudo` does not pass your SSH agent and root has no key. Use `sudo --preserve-env=SSH_AUTH_SOCK lab-check`, or pull the way you normally do and run `sudo lab-check --no-fetch`.  |

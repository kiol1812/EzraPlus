# GPU Lease

A lease tells everyone on the lab machine that an experiment holds part of the GPU. Experiments take leases; Ezra reads them and refuses to load its model when that would cut into a lease. This file is the contract shared with the Lab Server project (the `uv run` resource check and the Gitea Actions runner).

## Directory

Leases live in `/run/gpu-leases/` (override with `EZRA_GPU_LEASE_DIR`). It is on tmpfs, so it is empty after a reboot, and it is sticky and world-writable, so every user can create leases but only remove their own:

```shell
sudo cp deploy/tmpfiles.d/gpu-leases.conf /etc/tmpfiles.d/
sudo systemd-tmpfiles --create
```

If the directory does not exist, Ezra does no GPU checks at all; this is the case on development laptops.

## Lease file

One JSON file per lease, named `<user>-<pid>.json`:

```json
{
  "user": "alice",
  "pid": 41213,
  "vram_mib": 20480,
  "command": "uv run train.py --epochs 100",
  "started_at": 1795800000.0
}
```

| Field        | Meaning                                                              |
| ------------ | -------------------------------------------------------------------- |
| `user`       | Login name of the owner                                              |
| `pid`        | Process that holds the lease; the lease ends when this process exits |
| `vram_mib`   | GPU memory reserved, in MiB                                          |
| `command`    | What is running, shown to other users                                |
| `started_at` | Unix time the lease was taken                                        |

A lease whose `pid` no longer exists is stale and ignored by readers. Writers delete their own stale leases before writing a new one.

## Rules

Let `total` and `used` come from `nvidia-smi`, `reserved` be the sum of `vram_mib` over live leases, and `ollama` the VRAM of models Ollama has loaded.

- **An experiment may start** if `vram_mib <= min(total - used + ollama, total - reserved)`. Ollama models count as free because they can be unloaded; the writer unloads them only if the experiment does not fit otherwise.
- **Ezra may load a model** of size `need` if it is already loaded, if there are no live leases, or if `need <= min(total - used, total - reserved - ollama)`. Otherwise it tells the user who holds the GPU. Its embedding model follows the same rule and falls back to keyword search.

Taking the minimum of the reservation and actual usage covers both directions: an experiment that has not yet allocated its full reservation is still protected, and memory used by a process whose wrapper was killed is still counted.

Experiments that do not take a lease are not protected. That is the reason to run them through the wrapper below, or through a `uv run` wrapper built on it.

## Reference writer: `ezra-gpu`

```shell
ezra-gpu run --vram 20G -- uv run train.py   # reserve 20 GiB for the command
ezra-gpu run -- uv run train.py              # without --vram: reserve the whole GPU
ezra-gpu status                              # GPU memory, leases, loaded models, headroom
```

`ezra-gpu run` checks the rule above, writes the lease with its own PID, unloads Ollama models if needed, runs the command, and removes the lease when the command exits. It exits with the command's exit code (`128 + N` if the command was killed by signal N), or 75 if the GPU is busy. SIGTERM, which Gitea Actions sends when a job is cancelled, is forwarded to the command, and the lease is kept until the command has exited.

In a Gitea Actions workflow, wrap the training step:

```yaml
- name: Train
  run: ezra-gpu run --vram 20G -- uv run train.py --epochs ${{ inputs.epochs }}
```

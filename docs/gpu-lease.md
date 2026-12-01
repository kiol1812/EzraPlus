# GPU Lease

A lease tells everyone on the lab machine that an experiment holds part of the GPU. Experiments take leases, whether they run in a terminal, through the `uv` / `python` wrappers, or in a Gitea Actions job container. Ezra and the `lab-status` service read them. This file is the contract between those parts.

## Directory

Leases live in `/run/gpu-leases/` (override with `EZRA_GPU_LEASE_DIR`). It is on tmpfs, so it is empty after a reboot. It is sticky and world-writable, so everyone can take leases but only remove their own; it is owned by `labstatus`, so the `lab-status` service (run as that system account) can remove stale ones:

```shell
sudo cp deploy/tmpfiles.d/gpu-leases.conf /etc/tmpfiles.d/
sudo systemd-tmpfiles --create
```

Gitea job containers see it through the runner's `container.options`, e.g. `--gpus all -v /run/gpu-leases:/run/gpu-leases -v /usr/local/bin/gpu-lease:/usr/local/bin/gpu-lease:ro`.

If the directory does not exist, Ezra does no GPU checks; this is the case on development laptops.

## Lease file

One JSON file per lease, `<owner>-<token>.json`:

```json
{
  "owner": "alice",
  "source": "actions",
  "command": "uv run train.py --epochs 100",
  "vram_mib": 20480,
  "started_at": 1795800000.0,
  "pid": 12,
  "job": "alice/mnist #42",
  "container": "19042ea55c90...",
  "version": 2
}
```

| Field        | Meaning                                                                         |
| ------------ | ------------------------------------------------------------------------------- |
| `owner`      | Login name, or the Gitea actor for Actions jobs                                 |
| `source`     | `shell`, `actions`, or another tag set through `GPU_LEASE_SOURCE`               |
| `command`    | What is running, shown to other users                                           |
| `vram_mib`   | GPU memory reserved, in MiB                                                     |
| `started_at` | Unix time the lease was taken                                                   |
| `pid`        | PID of the writer in its own PID namespace (informational)                      |
| `job`        | `repo #run` for Actions jobs                                                    |
| `container`  | Docker container ID when the writer runs in a container, for matching processes |

## Liveness: flock

A lease is **live while some process holds an exclusive `flock` on its file**. Readers open the file read-only and try a non-blocking shared lock; if that fails, the lease is live. When the holder exits, is killed, or its container is removed, the kernel releases the lock and the lease becomes stale. A bind mount shares the same file, so this works between job containers and the host, and PID namespaces and PID reuse do not matter.

The locked file descriptor is inherited by the experiment, so killing only the wrapper does not end the lease while the experiment runs.

Writers:

1. Take the directory-wide admission lock (`.admission.lock`), so two writers cannot claim the same memory.
2. Check the reservation rule below, and delete stale lease files they are allowed to delete.
3. Write the lease to a temporary file, lock it, then rename it into place, so readers never see an unlocked new lease.
4. Release the admission lock, then wait until the GPU really has the memory free before starting the command.

Open files in the directory without `O_CREAT` when they may already exist: `fs.protected_regular` (on by default with systemd) forbids `O_CREAT` on another user's file in a sticky, world-writable directory, even read-only. tmpfiles therefore creates `.admission.lock` at boot, owned by `labstatus`.

## Rules

Let `total` and `used` come from `nvidia-smi`, `reserved` be the sum of `vram_mib` over live leases, and `ollama` the VRAM of models Ollama has loaded.

- **An experiment is admitted** if `vram_mib <= total - reserved`. It then waits (default 120 s) until `total - used >= vram_mib`; Ollama models are unloaded to make room, by the writer when it runs on the host and by `lab-status` for job containers. If the memory does not free up, something without a lease is using the GPU, and the writer gives up.
- **Ezra may load a model** of size `need` if it is already loaded, if there are no live leases, or if `need <= min(total - used, total - reserved - ollama)`. Otherwise it tells the user who holds the GPU. Its embedding model follows the same rule and falls back to keyword search. Ezra checks this before every step of a turn, so an experiment that takes the memory stops a conversation between steps; a running answer finishes first, because Ollama unloads a model only after its running requests.
- **Reservations are not enforced.** At the start of a turn Ezra warns, once per reservation, when reservations starting within 30 minutes (or started without their owner's lease yet) would leave no room for its model: `need > total - reserved - booked`.

Taking the minimum of reservations and actual usage covers both directions: an experiment that has not yet allocated its full reservation is still protected, and memory used without a lease is still counted. Experiments that skip the lease are not protected; `lab-status` records them as unregistered. A lease is not a hard limit either: `lab-status` records an experiment whose processes use more than 256 MiB over its `vram_mib`, once per lease, since others were admitted against that reservation.

## Writer: `gpu-lease`

`src/ezra/gpu/gpu_lease.py` uses only the standard library, so it can be copied to `/usr/local/bin/gpu-lease` and mounted into job containers without installing Ezra.

```shell
gpu-lease run --vram 20G -- uv run train.py   # reserve 20 GiB for the command
gpu-lease run -- uv run train.py              # without --vram: reserve the whole GPU
gpu-lease run --vram 8G --wait 300 -- ...     # wait up to 5 minutes for the memory
gpu-lease status                              # GPU memory and live leases
gpu-lease free                                # MiB a new experiment could use: min(total - used + ollama, total - reserved)
```

It exits with the command's exit code (`128 + N` if the command was killed by signal N), or 75 if the GPU is busy. When the memory does not free up in time while Ollama still has a model loaded, it says so, since Ezra is then most likely finishing an answer. SIGTERM, which Gitea Actions sends when a job is cancelled, is forwarded to the command.

In a workflow, wrap the training step:

```yaml
- name: Train
  run: gpu-lease run --vram 20G -- uv run train.py --epochs ${{ inputs.epochs }}
```

# Process snapshot

How Hibernus makes a process snapshot on the checkpoint host and restores it on the restore host without modifying the training code.

## Checkpoint host

1. `hib run` collects the host fingerprint (`gpu`, `driver`, `kernel`) in Go and starts the training process in a new session as the Supervisor's direct child. Its stdin reads from `/dev/null`, and its stdout and stderr go to `<workload>.log` in the run directory. `hib run` copies new lines from that file to its own output.
2. When the host can make a process snapshot (Linux, root, `CAP_SYS_ADMIN`, CRIU 3.17+, and `HIB_RUN_DIR`/`--store` on `/`), the training process starts as PID 1 of new PID and mount namespaces. Before execing the training script, it mounts its own `/proc`, keeps only the 8 allowed mounts (`/`, `/proc`, `/dev`, `/dev/shm`, `/dev/pts`, `/sys`, `/sys/fs/cgroup`, `/run`), and reopens stdin, stdout, and stderr inside its mount namespace.
3. When `hib checkpoint` arrives, the Supervisor immediately runs `criu dump` against the training process PID. CRIU freezes the process, invokes `cuda-checkpoint` through its CUDA plugin if the GPU is open, writes the images, and ends the process.
4. The Supervisor copies the output file into the restore point folder (`<workload>/ckpt-<seq>-<attempt>/`), hashes and verifies every file, writes `manifest.json` locally, and (if `--remote` is set) uploads all files and `manifest.json` last. If capture or upload fails, no manifest is published, leaving any previous complete restore point intact.

## Restore host

1. `hib restore` downloads (if `s3://`) and loads `manifest.json`, verifies every file's size and SHA-256 checksum, and refuses damaged restore points explicitly.
2. It collects this host's fingerprint in Go and refuses if `gpu`, `driver`, or `kernel` differs from the checkpoint host's.
3. It restores the output file to its recorded path, declares itself a subreaper, opens the Supervisor socket in `Restoring`, and runs `criu restore --restore-detached --pidfile` in a private mount namespace with `--root` on a bare bind of `/`.
4. CRIU brings the training process back as PID 1 of a new PID namespace (with CUDA state restored by `cuda-checkpoint`) and exits, handing the process to the Supervisor.
5. The Supervisor watches the restored process briefly to catch an immediate post-restore crash. If it stays alive (or exits 0 cleanly), the Supervisor moves to `Running`, carries `sequence` forward, and supervises the process until exit or the next `hib checkpoint`.

## What the restore host must match

- **Host fingerprint:** Same GPU model, NVIDIA driver version, and Linux kernel release.
- **Files at the same paths:** Python, virtual environments, training scripts, datasets, and every shared library the process mapped. CRIU refuses a restore if a mapped library differs.
- **Root filesystem for `HIB_RUN_DIR` and `--store`:** Both must sit on the filesystem mounted at `/`.

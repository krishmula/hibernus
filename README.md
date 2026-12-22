<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/hibernus-logo-dark.svg">
    <img src="docs/assets/logo/hibernus-logo-light.svg" alt="Hibernus" width="420">
  </picture>
</p>

# Hibernus

Hibernus lets an unmodified single-GPU training workload resume after a disruption. A Supervisor runs the training process. When a disruption handler runs `hib checkpoint`, the Supervisor captures a **process snapshot** with CRIU and `cuda-checkpoint`, verifies the files, publishes the restore point, and prints its location. A launcher can then run `hib restore` on a compatible restore host to continue from the exact point where the process stopped.

Before restoring, `hib restore` verifies every file against `manifest.json` and refuses a host whose **fingerprint** (GPU model, NVIDIA driver version, and Linux kernel release) differs from the checkpoint host's. Restore points go to a local folder, and optionally to an S3 bucket.

## Build and run CPU tests

From the repository root, with Go installed:

```sh
make check
```

`make check` builds `bin/hib`, runs `go vet ./...`, runs the CPU unit tests with `-race` (covering manifest v3, host fingerprint parsing, folder layout, S3/local/memory storage, retries, corruption handling, and Supervisor state transitions), and checks the Linux build.

End-to-end checkpoint and restore tests require Linux with root (`CAP_SYS_ADMIN`), CRIU 4.0 or later, and `cuda-checkpoint` on compatible NVIDIA GPU hosts. [examples/deterministic/train.py](examples/deterministic/train.py) is an unmodified deterministic PyTorch workload for verifying two-disruption equivalence against an uninterrupted run.

## Run a workload

Build with `make build`, then start the Supervisor on a Linux host as root:

```sh
sudo ./bin/hib run --workload demo --store ./store python3 examples/deterministic/train.py
```

The Supervisor shows the training process's output and keeps it in `$TMPDIR/hib-<uid>/<workload>.log` (set `HIB_RUN_DIR` to move it). Both `HIB_RUN_DIR` and `--store` must sit on the filesystem mounted at `/`.

In a second terminal, inspect the workload and checkpoint it:

```sh
sudo ./bin/hib status --workload demo
location=$(sudo ./bin/hib checkpoint --workload demo --deadline 90s)
```

`--deadline` is when the host goes away, as a duration or an RFC 3339 time, such as the time in an AWS spot notice. Restore it with:

```sh
sudo ./bin/hib restore --store ./store "$location"
```

### Keep restore points in S3

To restore on another host, start the workload with `--remote`. A checkpoint counts as done only after every process snapshot file and `manifest.json` (uploaded last) are verified in the bucket, and `hib checkpoint` prints its `s3://` location. Credentials and region come from the standard AWS chain.

```sh
sudo hib run --workload demo --remote s3://<bucket> <command> [args...]
sudo hib restore s3://<bucket>/demo/                   # the newest complete restore point
sudo hib restore s3://<bucket>/demo/ckpt-<N>-<attempt>/
```

Restore downloads and verifies the restore point into the store folder first. A restored workload publishes later checkpoints to the same bucket with an incremented sequence number (`ckpt-2-...`, `ckpt-3-...`). `hib run` refuses a workload name that already has a complete restore point in the bucket.

### Host requirements

Process snapshots need a Linux host, `hib` running as root with `CAP_SYS_ADMIN`, CRIU 4.0 or later, and `cuda-checkpoint` on `PATH` for GPU workloads. [scripts/install-host.sh](scripts/install-host.sh) installs both on Ubuntu and stops automatic package upgrades.

CRIU restores a process only when every library it loaded is byte-identical on the restore host. Launch every host of a workload from one image, run the install script on each, and compare the `packages` line it prints.

### Example disruption handler and launcher

[examples/demo](examples/demo) has the two pieces outside Hibernus, for a demo across two hosts:

- `disruption-handler.sh <workload>` runs on the checkpoint host. It polls for the AWS spot notice, or reads one from `NOTICE_FILE`, and runs `hib checkpoint` with the notice's deadline.
- `launcher.sh s3://<bucket>/<workload>/` runs on the restore host. It waits for a complete restore point in S3, then runs `hib restore`.

## Further reading

- [Roadmap](ROADMAP.md)
- [Process snapshot design](docs/design/process-snapshot.md)
- [Restore point and protocol formats](docs/design/data-shapes.md)
- [System design (historical v1 context)](docs/design/system-design.md)
- [Original implementation plan and results](docs/design/v1-plan.md)
- [Prior art](docs/research/prior-art.md)
- [Apache 2.0 license](LICENSE)

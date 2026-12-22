<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/hibernus-logo-dark.svg">
    <img src="docs/assets/logo/hibernus-logo-light.svg" alt="Hibernus" width="420">
  </picture>
</p>

# Hibernus

Hibernus lets a training workload resume after a disruption. A Supervisor runs the training process. When a disruption handler runs `hib checkpoint`, the training hook finishes the current update and pauses before reading the next batch. The Supervisor writes a restore point and prints its location. A launcher can then run `hib restore` to continue from the next update.

A restore point has two layers:

- The **process snapshot** holds the training process as the operating system sees it, including GPU memory. CRIU and `cuda-checkpoint` make it. A restore tries it first, and the training process continues exactly where it stopped.
- The **application checkpoint** holds the state the training loop owns: the model, optimizer, RNG states, and data position. When the process snapshot is missing or fails, the restore falls back to it and starts a fresh training process with the recorded command.

Before either path, restore verifies the files against the manifest and refuses a host whose fingerprint (GPU, driver, CUDA, cuDNN, PyTorch, and kernel versions) differs from the checkpoint host's. Restore points go to a local folder, and optionally to an S3 bucket.

## Try a checkpoint and restore

From the repository root, with Go 1.27.4, Python 3.10 or later, uv, Make, and Bash installed, run the local example. It uses a toy training loop and requires no GPU, CRIU, or root.

```sh
make e2e
```

The example builds `bin/hib`, installs the training hook in `.venv`, and starts a 12-step workload. It checkpoints the workload, checks that it stays paused, then stops the training process to simulate losing the checkpoint host. It also checks that restore rejects a damaged application checkpoint. On success it prints the last completed step and the first step after restore. Without CRIU, the restore points hold only the application checkpoint.

## Run a workload

Build with `make build venv`, then start the Supervisor in one terminal:

```sh
./bin/hib run --workload toy --store ./store .venv/bin/python examples/toy/train.py
```

The Supervisor shows the training process's output and also keeps it in `$TMPDIR/hib-<uid>/<workload>.log` (set `HIB_RUN_DIR` to move it).

In a second terminal in the same directory, inspect the workload and checkpoint it:

```sh
./bin/hib status --workload toy
location=$(./bin/hib checkpoint --workload toy --deadline 10s)
```

`--deadline` is when the host goes away, as a duration or an RFC 3339 time, such as the time in an AWS spot notice. Once the checkpoint completes, press Ctrl-C in the first terminal to stop the paused workload. In the second terminal, restore it:

```sh
./bin/hib restore --store ./store "$location"
```

### Keep restore points in S3

To restore on another host, start the workload with `--remote`. A checkpoint then counts as done only after the restore point is in the bucket, and `hib checkpoint` prints its `s3://` location. Credentials and the region come from the standard AWS chain.

```sh
hib run --workload demo --remote s3://<bucket> <command> [args...]
hib restore s3://<bucket>/demo/          # the newest complete restore point
hib restore s3://<bucket>/demo/step-<K>-<attempt>/
```

Restore downloads and verifies the restore point into the store folder first. A restored workload publishes later checkpoints to the same bucket. `hib run` refuses a workload name that already has restore points in the bucket.

The restore host must also have the recorded working directory, the training command, and its dependencies.

### Turn on the process snapshot

The process snapshot needs a Linux host, `hib` running as root, CRIU 4.0 or later, and `cuda-checkpoint` for a training process that uses the GPU. Without them, `hib run` warns and writes only the application checkpoint. [scripts/install-host.sh](scripts/install-host.sh) installs both on Ubuntu and stops automatic package upgrades.

CRIU restores a process only when every library it loaded is byte-identical on the restore host. Launch every host of a workload from one image, run the install script on each, and compare the `packages` line it prints.

v1 supports only DataLoader `num_workers = 0`, so the process snapshot holds a single process.

### Minimum S3 permissions

For a bucket using S3-managed encryption, grant the workload's credentials these
[Amazon S3 permissions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-with-s3-policy-actions.html).

| Resource | Actions | Used for |
| --- | --- | --- |
| `arn:aws:s3:::<bucket>` | `s3:ListBucket` | Find complete restore points and check for an existing workload |
| `arn:aws:s3:::<bucket>/<workload>/*` | `s3:GetObject` | Verify uploads and download restore points |
| Same workload objects | `s3:PutObject`, `s3:AbortMultipartUpload` | Publish restore points and cancel failed multipart uploads |

A restore host needs write access if it will checkpoint again. Hibernus does
not need permission to delete objects or manage the bucket. If the bucket uses
a customer-managed KMS key, check its key policy and KMS permissions separately.

## Connect a training loop

Call `hibernus.connect()` and then `initialize()` before the first update. Call `boundary()` after the optimizer update, scheduler update, and gradient reset, before reading the next batch.

To include the training state in the application checkpoint, pass both calls a dict of the objects the loop owns. Each object needs `state_dict()` and `load_state_dict()`, as every PyTorch module, optimizer, and scheduler has. The hook also records the step and the Python, NumPy, and torch RNG states. An optional `config` dict holds plain values that must stay the same across a restore, such as the shuffle seed and batch size. A restore whose config differs fails before it changes anything.

```python
hib = hibernus.connect()
state = {"model": model, "optimizer": optimizer, "scheduler": scheduler}
config = {"seed": seed, "batch_size": batch_size}
step = hib.initialize(state, config)  # 0 on a fresh run; after a restore, the step it stopped at
...
hib.boundary(step, state, config)     # after each update
```

A restore from the process snapshot needs nothing more from the loop. The training process returns from `boundary()` and reads the next batch.

### Resume the data at the right batch

A restore from the application checkpoint starts the script again from the top. The hook restores the training state, but it can't move the loop back to its place in the data. To continue with exactly the batches an uninterrupted run would use, the loop must do two things:

1. Make each epoch's shuffle order depend only on a seed and the epoch number. With a plain `DataLoader(shuffle=True)`, pass `generator=g` and call `g.manual_seed(seed + epoch)` at the start of each epoch.
2. Skip the batches the epoch already used. With a fixed number of batches per epoch (`drop_last=True`), `epoch, skip = divmod(step, len(loader))` gives the place, and `itertools.islice(loader, skip, None)` skips that many batches.

`islice` reads the skipped batches and discards them. On a large dataset, a restore late in an epoch can spend minutes loading data before training continues. To avoid that, use a sampler that starts at a given batch, such as Accelerate's `skip_first_batches`.

A loop that does neither still restores. For the rest of that epoch, it repeats some samples and misses others. A restore from the process snapshot does not have this problem, because it continues the running DataLoader.

The [toy loop](examples/toy/train.py) tracks only a step number. The [plain PyTorch loop](examples/plain/train.py) is an ordinary training loop that follows the steps above. The [classifier](examples/classifier/train.py) is a harder test workload, with microbatches, batch norm, and an optional GradScaler, that passes one trainer object. Install their dependencies with `uv pip install --python .venv -e 'python[train]'`.

## Further reading

- [System design](docs/design/system-design.md)
- [Process snapshot design](docs/design/process-snapshot.md)
- [Restore point and protocol formats](docs/design/data-shapes.md)
- [Roadmap](ROADMAP.md)
- [Original implementation plan and results](docs/design/v1-plan.md)
- [Prior art](docs/research/prior-art.md)
- [Apache 2.0 license](LICENSE)

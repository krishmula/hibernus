# Hookless test

Checks whether CRIU can take a process snapshot of an unmodified PyTorch training loop at any
moment, with no training hook and no update boundary. `trainer.py` has no Hibernus code. `run.sh`
dumps it at a random moment mid-training, restores it on the same host, and compares every loss
with an uninterrupted run. The trainer is deterministic, so two uninterrupted runs print identical
losses, and any difference after a restore means the restore went wrong.

Two modes:

- `--sync-every 1`: the loop reads the loss after every step, so the CPU waits on the GPU each step.
- `--sync-every 10`: the CPU queues up to ten steps of GPU work ahead, so a dump finds more work in flight.

Run it as root on a GPU host after `scripts/install-host.sh`:

```sh
sudo bash scripts/hookless-test/run.sh /opt/pytorch/bin/python 6
```

## Results, 2026-11-28

One g5.xlarge (A10G, driver 580.126.09, CRIU 4.3, kernel 6.8.0-1052-aws). The model is a 6-layer
MLP of width 4096 with AdamW, about 100M parameters, and a step takes about 0.3 s. Each run has 300
steps, and each dump came 2 to 20 s after step 5.

| Mode | Trials | Losses match all 300 steps | Dump | Restore | Images |
|---|---|---|---|---|---|
| sync every step | 6 | 6 | 11.6 to 12.3 s | 2.4 to 2.5 s | 3.1 to 3.2 GB |
| sync every 10 steps | 6 | 6 | 12.3 to 12.4 s | 2.5 s | 3.2 GB |

CRIU's CUDA plugin waited for the GPU work in flight and captured a consistent state every time.

Not tested:

- Restoring on another host. Every restore here ran on the dump's host, with its PID free.
- Through `hib`. This test runs `criu` directly.
- Larger models, DataLoader workers, and more than one GPU.
- Whether each dump landed inside `optimizer.step()` itself. The dumps came at random moments, and
  almost all of a step's time is GPU compute and the CPU's random data.

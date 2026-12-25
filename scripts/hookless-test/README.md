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

## Two hosts, 2026-11-29

`two-host.sh` runs from a laptop that can SSH to both hosts. `host.sh` starts the trainer the way
`hib run` does, as PID 1 of new PID and mount namespaces with the mount allow list, through `hib`'s
internal command. It restores the way `hib restore` does, on a bare copy of `/`. Only the training
hook is missing.

```sh
scripts/hookless-test/two-host.sh ubuntu@<host A> ubuntu@<host B> 6
```

Two g5.xlarge hosts in different availability zones (us-east-1a and us-east-1c), from the same AMI,
each prepared by `scripts/install-host.sh`: the same driver (580.126.09), CRIU 4.3, kernel, and
package list. Uninterrupted runs on the two hosts printed identical losses. Each trial dumped on A
at a random moment, copied the images to B, and restored there.

| Trial | Mode | Steps logged at dump | Dump on A | Copy | Restore on B | Images | Result |
|---|---|---|---|---|---|---|---|
| 1 | sync every step | 18 | 13.8 s | 135 s | 3.7 s | 3.2 GB | losses match all 300 steps |
| 2 | sync every 10 steps | 50 | 13.8 s | 136 s | 3.8 s | 3.2 GB | losses match all 300 steps |
| 3 | sync every step | 61 | 13.2 s | 146 s | 3.8 s | 3.1 GB | losses match all 300 steps |
| 4 | sync every 10 steps | 90 | 13.2 s | 105 s | 3.8 s | 3.1 GB | losses match all 300 steps |
| 5 | sync every step | 37 | 13.7 s | 102 s | 3.7 s | 3.2 GB | losses match all 300 steps |
| 6 | sync every 10 steps | 70 | 14.0 s | 116 s | 3.9 s | 3.2 GB | losses match all 300 steps |

The trainer's host PID changed on every move, and it stayed PID 1 in its namespace. The copy is
slow because the hosts can't reach each other, so the images went through the laptop's home
connection. In real use they would go through S3 or straight between hosts.

A first attempt failed every dump with "A session leader of ... is outside of its pid namespace",
because the script called `setsid` outside the namespace. `hib run` makes the training process its
own session leader inside it, and `host.sh` now does the same.

Not tested:

- Through `hib run` and `hib restore` themselves. These scripts drive `criu` and `hib`'s internal
  commands directly, because `hib checkpoint` still waits for a training hook.
- Larger models, DataLoader workers, and more than one GPU.
- Whether each dump landed inside `optimizer.step()` itself. The dumps came at random moments, and
  almost all of a step's time is GPU compute and the CPU's random data.

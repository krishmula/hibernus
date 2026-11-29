# Revisit

Topics to explore in depth later. Each section says what the thing is, why Hibernus cares, what we
already learned, and what to read or try next.

## Contents

1. [/proc and namespaces](#1-proc-and-namespaces)
2. [CRIU](#2-criu)
3. [cuda-checkpoint](#3-cuda-checkpoint)
4. [DataLoaders: map-style and streaming](#4-dataloaders-map-style-and-streaming)
5. [num_workers](#5-num_workers)
6. [DDP](#6-ddp)
7. [FSDP](#7-fsdp)
8. [Kernel ranks](#8-kernel-ranks)

---

## 1. /proc and namespaces

### What happened (2026-11-25, phase 5 step 2)

Step 2 made `hib run` start the training process as PID 1 of a new PID namespace, so that CRIU can
give it the same PID on the restore host. On a g5.xlarge (A10G), torch inside that namespace could
not start CUDA: `torch.cuda.is_available()` returned False with "Error 304: OS call failed".

| How python started | CUDA |
|---|---|
| Plain | Works |
| New PID namespace, with the host's `/proc` (step 2 as merged) | Fails |
| New PID namespace and mount namespace, with its own `/proc` | Works |

`strace` showed the failing open: `/proc/self/task/9/comm`, "No such file". The thread ID 9 comes from
inside the namespace, and the host's `/proc` lists the thread under its host ID.

### What /proc is

- `/proc` holds no files on disk. It is a virtual filesystem, procfs. When a program reads
  `/proc/2321/status`, the kernel builds the answer from its process table at that moment.
- A procfs appears at `/proc` only because a process mounted it there (`mount -t proc proc /proc`).
  On the host, systemd does this at boot.

### How a /proc attaches to a PID namespace

- At mount time, the kernel stamps the procfs with the PID namespace of **the process that runs the
  mount**. The stamp never changes.
- That procfs then lists only the processes its namespace can see, names each by its number in that
  namespace, and answers `/proc/self` with the reader's number in that namespace.
- The host's `/proc` carries the host's stamp. That is why, inside our namespace, `echo $$` printed 1
  and `readlink /proc/self` printed the host PID.

### Why the training process sees the host's /proc today

A process resolves a path like `/proc` through its **mount namespace**: its table of "this folder
shows that filesystem". Step 2 makes a new PID namespace but no new mount namespace, so the training
process uses the host's table, and `/proc` there is the host's procfs.

```
today:
  training process ── PID namespace: new (it's PID 1)
                   └─ mount namespace: host's ── /proc ──> procfs stamped "host PID namespace"

after the fix (option A):
  training process ── PID namespace: new (it's PID 1)
                   └─ mount namespace: its own copy ── /proc ──> fresh procfs stamped "new PID namespace"
  host processes  ── mount namespace: host's ── /proc ──> host procfs (unchanged)
```

### The fix, in order, before the training script starts

1. **A new mount namespace** (`CLONE_NEWNS`). The training process gets a private copy of the mount
   table. Without it, a mount at `/proc` would change the one table every process on the host uses.
2. **Make the copy private** (`mount("", "/", MS_REC|MS_PRIVATE)`). systemd marks mounts *shared*, so
   a mount in one copy spreads to the others. Skip this, and the new `/proc` covers the host's.
3. **Mount a fresh procfs at `/proc` from inside the new PID namespace.** The mounter's namespace
   decides the stamp, so the training process itself must mount it. A mount from hib gets the host's
   stamp again.

Go can't run code in the child between starting it and running python. The usual answer, which
`runc` and `unshare` both use: hib starts a copy of itself as PID 1, the copy does steps 2 and 3, then
the copy `exec`s python. Exec swaps the program in the same process, so PID 1, the namespaces, and
the new `/proc` all stay.

### Open question for phase 5, answered (2026-11-28)

The question: with its own mount namespace, the training process has a mount table that CRIU must
dump and rebuild on the restore host. Will CRIU refuse some of the copied host mounts?

Yes, and at **dump**, not restore. On a g5.xlarge with the Deep Learning AMI, the namespace held 31
mounts, and `criu dump` refused 14 of them with `FS mnt ... unsupported`:

| Filesystem | Mounts |
|---|---|
| squashfs (snap packages) | 7, under `/snap` |
| ext4 | `/opt/dlami/nvme`, the local NVMe disk |
| vfat | `/boot/efi` |
| ramfs | `/run/credentials/systemd-sysusers.service` |
| configfs, bpf, efivarfs, hugetlbfs | `/sys/kernel/config`, `/sys/fs/bpf`, `/sys/firmware/efi/efivars`, `/dev/hugepages` |

The fix is an **allow list**. Before the training script runs, the training process detaches every
mount except `/`, `/proc`, `/dev`, `/dev/shm`, `/dev/pts`, `/sys`, `/sys/fs/cgroup`, and `/run`.
Its table is a private copy, so the host keeps all 31. Every host has the 8, and CRIU can rebuild
them. A keep list beats a remove list: a host with a mount nobody thought of still works. This is
decision 11 in `docs/design/process-snapshot.md`.

Option B, dropping the PID namespace, is no longer needed. Decision 8 is now Yes, and a taken PID
on the restore host no longer forces the fallback. Tested on two g5 hosts, with a second disruption
and with the old PID deliberately held: losses matched an uninterrupted run at every step.

Known limits of the allow list: the working directory and python must sit on a kept mount, and a
workload loses any data on another disk. The run directory and `--store` must sit on the filesystem
mounted at `/`. When either doesn't, as with a `--store` on the local NVMe disk, `hib` now skips the
process snapshot and its namespaces, with a warning, so the application checkpoint still works.

### An open file remembers its mount, not just its path

When a process opens a file, the kernel records which mount it came through, by mount ID. A mount
namespace starts as a copy of the host's mounts, and the copies get new IDs:

```
host's table                        training process's table (a copy)
  mount 25  /     (ext4)              mount 187  /     (copy of 25)
  mount 26  /dev  (devtmpfs)          mount 188  /dev  (copy of 26)
```

`hib run` opens `/dev/null` and the output file before the namespace exists, so the training
process inherited file descriptors on mounts 25 and 26. `criu dump` looked those up in the training
process's table, didn't find them, and stopped with `Can't lookup mount=26 for fd=0`. The fix: the
training process opens all three again by path inside its namespace before it execs the script.

### Every process has its own /

The kernel keeps a process's `/` as part of its mount namespace. `mount --bind / /tmp/x` without
`MS_REC` shows the same disk at `/tmp/x`, every file at every depth, but none of the mounts on top:
`dev`, `proc`, and `sys` show as empty folders. CRIU restores the training process's mounts inside
such a folder and makes it the process's `/`. The host's `/` is untouched, and both views share one
disk.

### Try it (any Linux, no GPU; for example `brew install lima`, `limactl start`, `lima`)

```sh
sudo unshare --pid --fork bash
echo $$                 # 1
readlink /proc/self     # the host PID
cat /proc/$$/comm       # systemd: /proc/1 is the host's PID 1
python3 -c "import threading, os; t = threading.get_native_id(); print(t, os.path.exists(f'/proc/self/task/{t}'))"   # 1 False
exit

sudo unshare --pid --fork --mount-proc bash
readlink /proc/self     # 1
cat /proc/1/comm        # bash
python3 -c "import threading, os; t = threading.get_native_id(); print(t, os.path.exists(f'/proc/self/task/{t}'))"   # 1 True
```

On a GPU host with torch:

```sh
T='import torch; print(torch.cuda.is_available())'
python -c "$T"                                          # True
sudo unshare --pid --fork python -c "$T"                # False, Error 304
sudo unshare --pid --fork --mount-proc python -c "$T"   # True
sudo unshare --pid --fork strace -f -e trace=openat python -c "$T" 2>&1 | grep 'task/.*ENOENT'
```

### Read

- `man 7 namespaces`, `man 7 pid_namespaces`, `man 7 mount_namespaces` (propagation: shared, private, slave)
- `man 5 proc`, `man 1 unshare` (see `--mount-proc` and `--propagation`)
- `man 2 clone`, `man 2 unshare`, `man 2 setns`
- How `runc` starts a container: its `nsexec` and re-exec trick
- Questions: Why must PID 1 of a namespace handle signals itself? What happens to a namespace when
  its PID 1 exits? What does a user namespace add, and could it let `hib run` work without root?

---

## 2. CRIU

### What it is

Checkpoint/Restore In Userspace. It writes a running Linux process tree to image files (memory,
registers, open files, sockets, signal handlers, threads) and later rebuilds the processes from those
images, on the same host or another.

### How it works, roughly

- **Dump:** CRIU attaches to each process with ptrace, injects a small piece of "parasite" code into
  it, and runs that code inside the process to read state only the process can see. It writes the
  images, then ends or resumes the process.
- **Restore:** CRIU forks processes with the original PIDs, maps memory back, reopens files by path at
  their old offsets, restores threads and signal state, then lets the processes run.

### What we learned (CRIU test, 2026-11-21, and step 2)

- CRIU 3.16 (Ubuntu 22.04's archive) can't restore rseq, which glibc 2.35 turns on, so the restored
  process segfaults. CRIU 4.3 from `ppa:criu/ppa` works. `hib` requires 3.17 or later.
- PID 1 of a namespace ignores SIGSTOP sent from inside it, so the Supervisor stops it from outside
  and confirms with `Wait4(WUNTRACED)`.
- `criu restore --restore-detached` plus a subreaper makes the Supervisor the restored process's
  parent. `--restore-sibling` also worked, but CRIU warns that some kernels lack support.
- CRIU reopens regular files by path and offset, and doesn't keep their contents. hib ships the output
  file itself.
- CRIU can't restore a terminal that belongs to a process outside the snapshot. Hence stdin from
  `/dev/null` and output to a file.
- Images: 5.2 MB for a plain Python process, 141 MB with torch loaded. Dump and restore each took
  0.1 s or less.
- After a restore, the kernel may hand SIGCONT to any thread, and CPython runs handlers only on the
  main thread, so the training hook waits in 100 ms slices.

### What we learned about mounts (2026-11-28)

- CRIU stops at the first mount it refuses, so a log names one at a time. To list them all, mark
  each refused mount external and dump again.
- `--external mnt[/snap/core22/3129]:k2` at dump means: don't capture this mount, just record key
  `k2` at that path. `--external mnt[k2]:/snap/core22/3129` at restore means: attach whatever the
  restore host has at that path. It works on one host, and breaks across hosts whose paths differ,
  such as snap revisions.
- Restoring a mount namespace needs `--root`: a folder where CRIU attaches each mount from the
  images, in order. Without `--root`, CRIU 4.3 hits an internal assertion (`BUG at
  criu/mount.c:48`). With `--root /`, the host's own `/dev` is already mounted there, and CRIU fails
  with "Device or resource busy". A bind of `/` without `MS_REC`, made in a private mount namespace,
  works. `hib restore` now does that.
- CRIU skips tracefs at dump. That is harmless once `--root` is set.
- After its CUDA plugin fails, CRIU can hang instead of exiting. `hib`'s dump deadline ends it.
- Without a mount namespace, none of this applies: the restore point holds no mount list, and the
  restored process simply uses the restore host's mounts.

### Read and try

- criu.org: "Usage", "Advanced usage", "What cannot be checkpointed", "External resources", "Mount points"
- `criu check --all` on a host, to see which kernel features are missing
- Questions: How does CRIU handle TCP connections (`--tcp-established`)? What does it do with a mount
  namespace and external mounts (`--external mnt[...]`)? Why does restore need the same PIDs? How do
  incremental dumps (`pre-dump`) cut the stop time?

---

## 3. cuda-checkpoint

### What it is

An NVIDIA utility that moves a process's CUDA state out of the GPU and back. CRIU alone can't dump GPU
memory or the driver's state, so phase 6 runs cuda-checkpoint before `criu dump` and after
`criu restore`.

### How it fits the process snapshot

```
checkpoint host: cuda-checkpoint (lock, then checkpoint) -> GPU memory copied into host memory, GPU released
                 criu dump                               -> host memory, now holding the GPU state, goes into the images
restore host:    criu restore                            -> process back, CUDA still checkpointed
                 cuda-checkpoint (restore, then unlock)  -> GPU memory copied back, CUDA resumes
```

### Things to check before phase 6

- Which driver version each feature needs (the toggle first, then separate lock, checkpoint, restore,
  and unlock actions in later drivers). The A10G host ran driver 595.112.07.
- The restore host needs the same GPU model and the driver it needs. The fingerprint already checks this.
- Limits: multi-GPU processes, CUDA IPC, UVM, and NCCL. A DDP or FSDP process holds NCCL communicators
  that no snapshot can carry to other hosts.
- How long the copy takes for a model that fills most of a 24 GB A10G, and whether that fits a 2
  minute spot warning. Measured on 2026-11-28, see below: it doesn't, past about 3 GB, on a
  default g5.xlarge.
- Whether CUDA started in a PID namespace with its own `/proc` (section 1) checkpoints cleanly.
  Yes, tested on 2026-11-28, across two hosts.

### Size test (2026-11-28)

A g5.xlarge (16 GB RAM, root disk on gp3 EBS at about 125 MB/s) ran an MLP with AdamW, sized by
depth. "GPU memory in use" counts weights, gradients, AdamW's two states, and the CUDA context: about
16 bytes per parameter plus 2 to 3 GB.

| GPU memory in use | `hib checkpoint` | Application checkpoint | CRIU dump | Restore to first step |
|---|---|---|---|---|
| 4.3 GB | 56 s | about 26 s, 2.3 GB | 29 s, 4.9 GB | 11 s |
| 9.4 GB | 228 s | about 148 s, 5.3 GB | 80 s, 9.9 GB | 119 s |
| 14.5 GB | failed, fell back | 8.3 GB | out of host memory | 23 s, from the application checkpoint |

Losses matched an uninterrupted run at every size.

- **Host memory caps the process snapshot.** `cuda-checkpoint` copies GPU memory into the
  process's host memory before CRIU writes it. At 14.5 GB on the 16 GB host, the kernel's
  out-of-memory killer killed the training process. A snapshot needs roughly as much free host
  memory as the GPU memory in use. A g5.2xlarge has 32 GB.
- **The disk sets the pace.** The dump writes at the disk's limit, and the restore reads at it.
- **The application checkpoint took most of the time at 9.4 GB,** at about 36 MB/s. Why is still
  open: `torch.save` copying each tensor off the GPU, the fsync, or memory pressure.

Open: faster storage (the local NVMe, once the `--store` problem in section 1 is fixed, or EBS
with provisioned throughput), writing less (skip the application checkpoint when a snapshot is
possible, or write the two in parallel, keeping the fallback in mind), and more host RAM.

### Read

- github.com/NVIDIA/cuda-checkpoint (README and the r5xx release notes)
- NVIDIA's technical blog post on checkpointing CUDA applications with CRIU
- CRIU's CUDA plugin (`criu/plugins/cuda`), which calls cuda-checkpoint for you

---

## 4. DataLoaders: map-style and streaming

### The two kinds of dataset

- **Map-style** (`torch.utils.data.Dataset`): has `__len__` and `__getitem__(i)`. A sampler picks the
  index order, such as a shuffled permutation seeded per epoch. Files on local disk, a numpy array, or
  an image folder usually look like this.
- **Iterable-style or streaming** (`torch.utils.data.IterableDataset`): has only `__iter__`. Samples
  arrive in stream order, often from object storage in shards. Examples: Hugging Face `datasets` with
  `streaming=True`, WebDataset, MosaicML `StreamingDataset`, torchdata pipes.

### Why Hibernus cares

The application checkpoint must hold the **data position**, so that a restore continues with the next
batch, not a repeated or skipped one.

- Map-style: the position is small and exact: epoch, shuffle seed, and the index into the permutation.
  The training hook's `config` already pins the seed and batch size.
- Streaming: the position lives in the stream: which shard, how far into it, the shuffle buffer's
  contents, and each worker's share. Many streaming libraries now offer `state_dict()` and
  `load_state_dict()` for this.
- With workers (section 5), batches the DataLoader prefetched but the loop didn't use yet must count as
  not consumed.

### Read and try

- PyTorch docs: `torch.utils.data` (dataset types, samplers, `worker_init_fn`, `get_worker_info`)
- torchdata `StatefulDataLoader`: a DataLoader with `state_dict()` that tracks prefetched batches
- MosaicML Streaming docs on deterministic resumption; Hugging Face `datasets` streaming and
  `IterableDataset.state_dict()`
- Exercise: train for 10 steps, write the DataLoader state at step 5, restore, and check that steps 6
  to 10 see the same batches with and without the restore.

---

## 5. num_workers

### What it is

The DataLoader argument that sets how many child processes load batches.

- `num_workers = 0`: the training process loads each batch itself, in the main thread.
- `num_workers = N > 0`: the DataLoader forks N worker processes. Each one loads batches and hands them
  back through queues and shared memory, `prefetch_factor` batches ahead. `persistent_workers` keeps
  them alive across epochs. `pin_memory` adds a thread that copies batches into pinned memory.

### Why v1 uses 0

- With workers, the training process is a process tree. CRIU must dump the whole tree, including the
  queues, pipes, and shared memory between the processes.
- Prefetched batches sit in flight at the update boundary, which complicates the data position.
- With workers, a new PID namespace holds several processes, and the restore must rebuild all of them
  with their PIDs.
- Phase 7 (workers) is out of v1. The glossary's **Training process** already counts DataLoader child
  processes, so the design leaves room for it.

### Questions

- Can the training hook drain or pause the workers at the update boundary, so the tree is quiet?
- Is it simpler to end the workers before the dump and restart them after the restore, from a stateful
  DataLoader's position?
- How much slower is training on our workloads with `num_workers = 0`?

---

## 6. DDP

### What it is

DistributedDataParallel. One process per GPU, possibly across several hosts. Each process (a *rank*)
holds a full copy of the model and trains on its own slice of each batch. After the backward pass, the
ranks average their gradients with an all-reduce over NCCL, so every copy stays identical.

### Why Hibernus cares

- **One update boundary for all ranks.** A checkpoint must catch every rank after the same step. The
  ranks need to agree on when to pause, for example with a barrier or by broadcasting a stop step.
- **The process snapshot can't carry the network.** NCCL communicators and TCP connections between
  hosts don't survive CRIU onto other hosts. A DDP restore likely relies on the application checkpoint,
  or tears down and rebuilds the process group around the snapshot.
- **The application checkpoint is easy.** Every rank holds the same model, so rank 0 can write it. Each
  rank still has its own data position and RNG state.
- **A disruption takes one host.** The other ranks block in an all-reduce until NCCL times out. Who
  notices, and who checkpoints?

### Read

- PyTorch tutorial: "Getting Started with Distributed Data Parallel"
- `torchrun` and elastic training: rendezvous, restarts, changing world size
- NCCL docs: communicators, `NCCL_ASYNC_ERROR_HANDLING`, timeouts

---

## 7. FSDP

### What it is

Fully Sharded Data Parallel. Like DDP, one process per GPU, but each rank holds only a **shard** of the
parameters, gradients, and optimizer state. Before a layer runs, the ranks all-gather its full
parameters. Afterwards they free them, and gradients go back to their owners with a reduce-scatter.
That spreads a model too large for one GPU across many. FSDP2 (`fully_shard`) is the current API.

### Why Hibernus cares

- **No rank holds the whole model.** Each rank writes its own shard, so the application checkpoint is a
  set of files, one per rank, plus metadata on how they fit together.
- **World size.** A restore onto a different number of GPUs needs resharding. PyTorch Distributed
  Checkpoint (DCP) can load a sharded checkpoint onto a different layout.
- **Everything from DDP applies**: one update boundary for all ranks, NCCL that no snapshot carries to
  other hosts, and one host's disruption stalling the rest.
- **The process snapshot per rank is large.** Each rank's GPU memory holds its shards plus all-gather
  buffers, so cuda-checkpoint has a lot to move.

### Read

- PyTorch docs: FSDP2 (`torch.distributed.fsdp.fully_shard`) and the FSDP tutorial
- PyTorch Distributed Checkpoint (`torch.distributed.checkpoint`): sharded state dicts, async writes, resharding
- The ZeRO paper (DeepSpeed), stages 1 to 3, which FSDP follows

---

## 8. Kernel ranks

Trace how a distributed rank from sections 6 and 7 maps to a Linux process and a CUDA device,
and how to tell which rank launched a CUDA kernel.

### Why Hibernus cares

A distributed restore needs to associate each rank's state with the training process and GPU
that will resume it. Check which parts of that mapping the Launcher assigns and which parts
Hibernus needs to record in the restore point.

### Try it

Run two ranks with `torchrun`. Log `RANK`, `LOCAL_RANK`, the Linux PID, and the selected CUDA
device from each process, then use a CUDA trace to map kernel launches back to the ranks.

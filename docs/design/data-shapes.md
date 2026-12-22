# Data shapes

The workload states, the v3 restore point manifest, the socket messages, and the folder layout.

## Workload states

The Supervisor is always in exactly one state. The state decides how the Supervisor answers every message.

### States

| State | Meaning | Training process |
|---|---|---|
| Restoring | `hib restore` is bringing the training process back on the restore host via `criu restore`. | starting / health check |
| Running | Training runs. | running |
| Checkpointing | A `hib checkpoint` request is in progress. The Supervisor runs `criu dump`, verifies files, uploads to remote (if set), and writes `manifest.json` last. | being dumped / stopped |
| Checkpointed | Final. The Supervisor published a verified restore point. | gone |
| Finished | Final. Training ended by itself with exit code 0. | gone |
| Failed | Final. Restore, checkpoint, or the training process failed. | gone or stopped |

### Transitions

| From | To | Trigger |
|---|---|---|
| (start) | Running | `hib run` |
| (start) | Restoring | `hib restore <location>` |
| Restoring | Running | `criu restore` succeeds and the restored process stays alive past the initial health window. |
| Restoring | Failed | `criu restore` fails or the restored process exits nonzero immediately. |
| Running | Checkpointing | `hib checkpoint` arrives. |
| Running | Finished | The training process exits 0. |
| Running | Failed | The training process exits nonzero or dies. |
| Checkpointing | Checkpointed | Process snapshot dump, verification, upload (if remote), and `manifest.json` all succeed. |
| Checkpointing | Failed | Dump fails, upload hits a permanent error, the deadline arrives, or the process dies before dump finishes. |

### How each state answers

| State | `hib checkpoint` arrives | Training process exits |
|---|---|---|
| Restoring | Queue it. When Restoring ends in Running, start the checkpoint. When it ends in Failed, exit nonzero. | Failed |
| Running | Switch to Checkpointing and start `criu dump` immediately. | Exit 0: Finished. Otherwise: Failed. |
| Checkpointing | Join the checkpoint in progress and get the same answer. | Expected during/after `criu dump`; otherwise Failed. |
| Checkpointed | Return the existing restore point. Exit 0. | Already gone. |
| Finished | Exit nonzero: nothing to checkpoint. | Already gone. |
| Failed | Exit nonzero: no restore point. | Already gone. |

`hib status` reports the current state and last completed checkpoint `sequence` in every state.

## Restore point manifest (schema v3)

A restore point is one folder (`<workload>/ckpt-<N>-<attempt>/`) locally and in S3. It holds the process snapshot files, `output.log`, and `manifest.json` (written and uploaded last).

```json
{
  "schema_version": 3,
  "workload": "demo",
  "sequence": 2,
  "created_at": "2026-12-22T10:01:12Z",
  "fingerprint": {
    "gpu": "NVIDIA A10G",
    "driver": "550.54.15",
    "kernel": "6.8.0-1015-aws"
  },
  "output": "/tmp/hib-0/demo.log",
  "files": [
    {"path": "process/core-1.img", "size": 4096, "sha256": "..."},
    {"path": "output.log", "size": 128, "sha256": "..."}
  ]
}
```

### Rules

1. The Supervisor writes and uploads `manifest.json` last, only after every process snapshot file is verified. A folder without `manifest.json` is not a complete restore point.
2. `sequence` starts at `1` for the first checkpoint of a workload and increments across restores (`2`, `3`, ...). Retries use a fresh `<attempt>` suffix (`YYYYMMDDTHHMMSSZ-<8 hex>`) so failed attempts never overwrite complete restore points.
3. `hib restore` refuses a folder without `manifest.json`, refuses a damaged or missing file in `files`, and refuses a host whose `fingerprint` differs from the checkpoint host's.

## Socket protocol

Only CLI commands talk to the Supervisor over `$HIB_RUN_DIR/<workload>.sock`:

- `{"op": "status"}` -> `{"state": "...", "sequence": N, "location": ..., "error": ...}`
- `{"op": "checkpoint", "deadline": "..."}` -> `{"ok": true, "location": "...", "manifest": {...}}` or `{"ok": false, "state": "...", "error": "..."}`

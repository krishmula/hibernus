# Hibernus roadmap

The first release should restore a single-GPU training workload on a compatible host without changes to the training code, dependencies, or launch command. The infrastructure team installs Hibernus. The end user runs the same command as before.

This is the proposed work order. The [original v1 plan](docs/design/v1-plan.md) records the earlier design and experiments. Its update boundary and application checkpoint requirements no longer define the release.

## First release

### 1. Remove the training hook and application checkpoint

Keep `hib run` temporarily to isolate the change. Reuse the deterministic workload from [PR #24](https://github.com/krishmula/hibernus/pull/24) as a test through the public CLI. That experiment controlled the namespaces before launch. It did not prove attachment to a running process.

- Make the Supervisor initiate the process snapshot, check compatibility independently, and detect restore failure without a message from the training process.
- Version the manifest. Replace training-step ordering with a per-workload checkpoint sequence that survives restore. Distinguish retries and define how older restore points are handled. Remove step assumptions from status, paths, and selection of the newest complete restore point.
- Publish only a verified process snapshot and manifest. A failed capture or upload must leave the previous complete restore point usable. Reject a damaged process snapshot explicitly.
- Update the design, glossary, examples, and CI alongside the change. Keep CPU tests for storage and failure handling. Identify tests that require Linux and a GPU.

**Done when** an unmodified deterministic workload survives two successive disruptions through the CLI on compatible GPU hosts. Compare sample order, losses, final parameters, and optimizer state with an uninterrupted run. Verify failed attempts cannot displace the last complete restore point.

### 2. Finish separating the repositories

Keep this independent of step 1. It can proceed alongside it if someone else owns it.

- **hibernus** owns capture, restore, compatibility checks, storage implementations, verification, generic installation requirements, minimal examples, and repeatable correctness tests.
- **hibernus-infra** owns team accounts, host provisioning, Terraform, IAM and lifecycle configuration, cloud-specific disruption handlers and launchers, and the team's demo and benchmark orchestration.

Reconcile the two local `move-team-terraform` branches against current main. Check both files under `deploy/aws` and the AWS-specific demo scripts separately. The existing removal branch covers only `deploy/terraform`. Preserve work on the demo branch. Verify the destination and all references before retiring copies. Document minimum S3 permissions in Hibernus.

**Done when** a clean Hibernus checkout can build and run local tests without team infrastructure, and the infrastructure repo can reproduce the two-host test against a specified Hibernus revision.

### 3. Make storage a choice

Keep the existing Store interface. Put S3 errors and URL handling behind the S3 implementation. Keep checksum verification, retries, publishing the manifest last, and selection of complete restore points common to all storage implementations.

Support `file://` destinations for mounted directories alongside `s3://`. Keep local staging separate from the destination. Today a staging directory outside the root filesystem can disable process snapshots. Test with an actual NFS mount before claiming NFS support. Defer native Azure Blob and GCS support until needed.

**Done when** the same publish, restore, retry, corruption, and partial-upload tests pass for both destinations, including a second checkpoint after restore. A failed upload must never appear complete.

### 4. Remove the launch command requirement

Start with ordinary `python train.py` on one GPU. Identify the running process from outside, capture it, and restore it on a second host. Test PID conflicts, mounts, open files, terminal output, and process ownership. If attachment alone fails, test infrastructure-managed preparation at launch while preserving the end user's command.

**Done when** the test from step 1 passes without `hib run` or Hibernus in the workload environment. Record which launch environments work before designing a long-running host service.

### 5. Investigate two-GPU DDP early

Run a small deterministic workload with two ranks on one host. Request checkpoints during communication as well as between operations. Inspect NCCL, GPU mappings, shared memory, and the distributed launcher. Compare both ranks with an uninterrupted run and detect hangs.

**Decision** Record what must be coordinated across processes before fixing the Supervisor design. A failed experiment can answer this question. Full DDP support comes after the first release.

### 6. Cover the whole single-GPU workload

Test DataLoader child processes, prefetching, pinned memory, persistent processes, shuffled data, and random transforms. Start with a local map-style dataset. Check exact sample order across epoch boundaries and compare final training state. Document unsupported streams and external resources.

**Done when** repeated disruptions produce no missing or repeated samples relative to the reference run, including when batches are already queued.

### 7. Establish release limits and run the demo

Measure capture, verification, upload, download, restore, and time to resumed progress separately. Check RAM and disk before capture. Test faster staging storage, missed deadlines, incompatible hosts, and repeated disruptions. Measure idle overhead against the original target of under 1%.

**Release when** the infrastructure repo can reproduce the full disruption and restore on fresh hosts within a documented deadline for published workload sizes. Publish supported configurations, measured results, and failure behavior.

## After the first release

8. **Multi-GPU on one host.** Resolve the DDP findings, test two then four GPUs, then FSDP with sharded state. Verify all ranks resume together with DataLoader child processes active.
9. **Kubernetes.** Test a DaemonSet on eligible GPU hosts, permissions, container runtime integration, and coordination with a replacement pod. Require unchanged workload images and commands.
10. **Multi-host training.** Coordinate capture across hosts and publish a restore point only when every participating host succeeds.
11. **Batch inference.** Test input progress and durable outputs. Define how to prevent duplicate writes after restore. This can move earlier if a concrete workload needs it.

## Long-term vision

Revisit migration across GPU generations, GPU counts, and vendors, including NVIDIA to AMD. Keep these research questions outside current release requirements.

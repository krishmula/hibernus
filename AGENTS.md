# Hibernus

## Working agreement

When introducing a feature or work item, prefix its name with one tag, [P0], [P1], or [P2]. Choose based on what the user still needs to understand about the change, regardless of delivery urgency.

## Glossary

**P0 (Mission Critical)**:
The user needs to understand this change now to explain or debug how Hibernus works.

**P1 (Worth Understanding)**:
The user would benefit from understanding this change and can come back to it later.

**P2 (Glue Code)**:
The user can skip reading this code.

**Supervisor**:
The long-running `hib` process for one workload on one host. It starts the training process as its child, and it checkpoints and restores that process on request.
_Avoid_: agent, node agent

**Disruption handler**:
The script or person on the workload's host that notices a disruption signal and runs `hib checkpoint`. It is outside Hibernus.
_Avoid_: caller

**Launcher**:
Whatever brings up the restore host and runs `hib restore` there, such as an Auto Scaling group, SkyPilot, or a person. It is outside Hibernus.
_Avoid_: relauncher

**Host**:
A Linux computer with an NVIDIA GPU where Hibernus runs.
_Avoid_: node, box, machine

**Checkpoint host**:
The host where a checkpoint happens, because it is about to go away.
_Avoid_: old host, saving host

**Restore host**:
The host where `hib restore` brings the workload back.
_Avoid_: new host

**Disruption**:
An event that takes a host away from a workload, such as a spot reclaim or host maintenance.
_Avoid_: preemption, interruption

**Restore point**:
A verified process snapshot from one checkpoint, plus a manifest. A restore uses one restore point.
_Avoid_: checkpoint (for the pair), save set

**Checkpoint**:
The act of capturing a running workload and publishing a restore point. A disruption handler starts one with `hib checkpoint`.
_Avoid_: save, save request

**Workload**:
One run of a program, from `hib run` until it finishes, that Hibernus keeps alive across disruptions. It is either a training workload or an inference workload.
_Avoid_: job

**Training process**:
The Linux process, with its DataLoader child processes, that runs a training workload on one host. The Supervisor starts it as its child.

**Process snapshot**:
The OS-level capture of the training process, including GPU memory, made by CRIU and `cuda-checkpoint`.

**Fingerprint**:
The GPU model, NVIDIA driver version, and Linux kernel release of a host. A restore runs only on a host whose fingerprint matches the checkpoint host's.

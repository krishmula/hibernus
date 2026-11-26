//go:build linux

package main

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

// isolate starts the training process in its own session. As root, it also makes the training
// process PID 1 of a new PID namespace, so that criu restore can give it the same PID on the
// restore host. Without root, CRIU can't run, so hib makes no process snapshot and needs no namespace.
//
// A new PID namespace needs its own /proc. The host's /proc lists processes by their host PIDs, so
// a process that looks itself up by its PID in the namespace finds nothing there. CUDA does exactly
// that when it starts. So the training process also gets a new mount namespace, and starts as a copy
// of hib that mounts a fresh /proc, then becomes the training script (see startTrainingProcess).
func isolate(child *exec.Cmd) {
	child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if os.Geteuid() != 0 || child.Err != nil {
		return // child.Err: the command wasn't found, and Start reports it as it is
	}
	child.SysProcAttr.Cloneflags = syscall.CLONE_NEWPID | syscall.CLONE_NEWNS
	child.Args = append([]string{"hib", startTrainingProcessCommand, child.Path}, child.Args...)
	child.Path = "/proc/self/exe" // this hib, read through the host's /proc before the child starts
}

// startTrainingProcess runs as PID 1 of the new namespaces. It gives them their own /proc, then
// replaces itself with the training script, which keeps PID 1, the namespaces, and the new /proc.
// args are the program's path, then its argv.
func startTrainingProcess(args []string) int {
	if len(args) < 2 {
		fmt.Fprintln(os.Stderr, "hib: "+startTrainingProcessCommand+" needs a program and its argv")
		return exitBadCommand
	}
	if err := mountOwnProc(); err != nil {
		fmt.Fprintf(os.Stderr, "hib: give the training process its own /proc: %v\n", err)
		return exitFailed
	}
	err := syscall.Exec(args[0], args[1:], os.Environ()) // returns only on failure
	fmt.Fprintf(os.Stderr, "hib: start %s: %v\n", args[0], err)
	return exitFailed
}

func mountOwnProc() error {
	// The mount namespace starts as a copy of the host's mounts, and systemd marks them shared, so a
	// mount here would spread back to the host. Private stops that.
	if err := syscall.Mount("", "/", "", syscall.MS_REC|syscall.MS_PRIVATE, ""); err != nil {
		return fmt.Errorf("make the mounts private: %w", err)
	}
	// Detach the host's /proc rather than mount over it, so CRIU has one /proc to dump, and none of
	// the mounts under the host's /proc, such as binfmt_misc.
	if err := syscall.Unmount("/proc", syscall.MNT_DETACH); err != nil {
		return fmt.Errorf("detach the host's /proc: %w", err)
	}
	// The kernel ties a new procfs to the PID namespace of the process that mounts it: this one.
	if err := syscall.Mount("proc", "/proc", "proc", syscall.MS_NOSUID|syscall.MS_NODEV|syscall.MS_NOEXEC, ""); err != nil {
		return fmt.Errorf("mount /proc: %w", err)
	}
	return nil
}

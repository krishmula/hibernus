//go:build !linux

package main

import (
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

// isolate starts the training process in its own session. Only Linux has PID namespaces and CRIU,
// so elsewhere the session is all.
func isolate(child *exec.Cmd, namespaces bool) {
	child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}

// startTrainingProcess exists only on Linux, where isolate starts it.
func startTrainingProcess(args []string) int {
	fmt.Fprintln(os.Stderr, "hib: "+startTrainingProcessCommand+" runs only on Linux")
	return exitBadCommand
}

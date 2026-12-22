package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/supervisor"
)

const (
	imagesDir  = "process"    // CRIU's images, inside the restore point folder
	outputCopy = "output.log" // the training process's output file, as it was at the dump
)

// restoreHealthWait is how long hib restore watches a newly restored process to catch an immediate
// post-restore crash (such as a bad rseq or CUDA state) before marking the restore successful.
var restoreHealthWait = 200 * time.Millisecond

// superviseSnapshot restores the workload from the process snapshot and supervises it until it exits.
func superviseSnapshot(cfg supervisor.Config, root string, m manifest.Manifest) (int, error) {
	if cfg.Snapshot == nil {
		return 0, fmt.Errorf("this host can't restore a process snapshot: %s", cfg.NoSnapshot)
	}

	// The session comes first: it refuses when another Supervisor already runs this workload, before
	// anything here touches that workload's output file.
	se, err := openSession(cfg, true)
	if err != nil {
		return 0, err
	}
	// CRIU reopens the output file by its path and offset, so it must be back at that path first.
	output, err := restoreOutput(root, m.Output)
	if err != nil {
		se.sup.RestoreFailed(err.Error())
		se.close()
		return 0, err
	}
	defer output.Close()

	process, err := restoreProcess(root)
	if err != nil {
		se.sup.RestoreFailed(err.Error())
		se.close()
		return 0, err
	}
	exited := waitFor(process)
	abort := func(reason string) {
		process.Kill()
		<-exited
		se.sup.RestoreFailed(reason)
		se.close()
	}

	// Watch briefly for an immediate post-restore crash or signal.
	select {
	case sig := <-se.signals:
		abort(fmt.Sprintf("%v during restore", sig))
		return canceled(sig)
	case code := <-exited:
		if code != 0 {
			reason := fmt.Sprintf("the restored training process exited immediately with code %d", code)
			se.sup.RestoreFailed(reason)
			se.close()
			return 0, errors.New(reason)
		}
		// The restored process ran and exited cleanly with 0 before the health window ended.
		se.sup.RestoreSucceeded(process.Pid)
		fmt.Fprintf(os.Stderr, "hib restore: restored the process snapshot (sequence %d)\n", m.Sequence)
		return se.run(process, exitCodeOf(0), output), nil
	case <-time.After(restoreHealthWait):
	}

	se.sup.RestoreSucceeded(process.Pid)
	fmt.Fprintf(os.Stderr, "hib restore: restored the process snapshot (sequence %d)\n", m.Sequence)
	return se.run(process, exited, output), nil
}

// errCanceled means a signal ended hib restore.
var errCanceled = errors.New("canceled")

// canceled returns the shell's exit code for sig, such as 130 for SIGINT.
func canceled(sig os.Signal) (int, error) {
	fmt.Fprintf(os.Stderr, "hib restore: %v during the restore, so hib stops\n", sig)
	code := exitFailed
	if s, ok := sig.(syscall.Signal); ok {
		code = 128 + int(s)
	}
	return code, errCanceled
}

func exitCodeOf(code int) <-chan int {
	ch := make(chan int, 1)
	ch <- code
	return ch
}

// restoreOutput puts the output file from the restore point back at path, and returns a reader at
// its end, so hib copies only what the training process writes from now on.
func restoreOutput(root, path string) (*os.File, error) {
	if err := copyFile(filepath.Join(root, outputCopy), path); err != nil {
		return nil, fmt.Errorf("put the output file back: %w", err)
	}
	output, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if _, err := output.Seek(0, io.SeekEnd); err != nil {
		output.Close()
		return nil, err
	}
	return output, nil
}

// criuRelease is a CRIU version.
type criuRelease struct{ major, minor int }

// parseCRIUVersion reads the output of criu --version, which starts with "Version: 4.3".
func parseCRIUVersion(out string) (criuRelease, error) {
	var v criuRelease
	if _, err := fmt.Sscanf(out, "Version: %d.%d", &v.major, &v.minor); err != nil {
		return criuRelease{}, fmt.Errorf("read the CRIU version from %q", strings.TrimSpace(out))
	}
	return v, nil
}

func (v criuRelease) atLeast(major, minor int) bool {
	return v.major > major || v.major == major && v.minor >= minor
}

// usable requires CRIU 3.17, the first that restores glibc's rseq.
func (v criuRelease) usable() error {
	if !v.atLeast(3, 17) {
		return fmt.Errorf("CRIU %d.%d is older than 3.17, which can't restore glibc's rseq", v.major, v.minor)
	}
	return nil
}

// gpuProblem says why a training process with the GPU open can't be dumped, or "" when it can.
// CRIU's CUDA plugin, which first shipped in CRIU 4.0, runs cuda-checkpoint during the dump and
// the restore. A host without a GPU has no problem to report.
func (v criuRelease) gpuProblem(hasGPU, hasCudaCheckpoint bool) string {
	switch {
	case !hasGPU:
		return ""
	case !v.atLeast(4, 0):
		return fmt.Sprintf("CRIU %d.%d has no CUDA plugin; install CRIU 4.0 or later", v.major, v.minor)
	case !hasCudaCheckpoint:
		return "cuda-checkpoint is not on PATH; install it from github.com/NVIDIA/cuda-checkpoint"
	}
	return ""
}

// copyFile copies src to dst, replacing dst, and makes dst's folder if it is missing.
func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		return err
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

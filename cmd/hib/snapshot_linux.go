//go:build linux

package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/krishmula/hibernus/internal/supervisor"
)

// prSetChildSubreaper is PR_SET_CHILD_SUBREAPER from linux/prctl.h.
const prSetChildSubreaper = 36

// processSnapshotter returns CRIU when this host can make a process snapshot. Otherwise it says
// why not, and hib warns that restore points hold only the application checkpoint. On a host with
// an NVIDIA GPU, it also warns when a training process that uses the GPU can't go into the snapshot.
// output is the training process's output file, in the run directory, and store holds restore points.
func processSnapshotter(output, store string) (supervisor.Snapshotter, string) {
	version, err := criuVersion()
	if err == nil {
		err = version.usable()
	}
	if err == nil {
		err = canCreateNamespaces()
	}
	if err == nil {
		err = onRootFilesystem(filepath.Dir(output), store)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "hib: no process snapshot, so restore points hold only the application checkpoint: %v\n", err)
		return nil, err.Error()
	}
	_, lookErr := exec.LookPath("cuda-checkpoint")
	gpu := version.gpuProblem(hostHasGPU(), lookErr == nil)
	if gpu != "" {
		fmt.Fprintf(os.Stderr, "hib: a training process that uses the GPU gets no process snapshot: %s\n", gpu)
	}
	return criu{output: output, gpuProblem: gpu}, ""
}

// criuVersion requires root, then asks criu for its version.
func criuVersion() (criuRelease, error) {
	if os.Geteuid() != 0 {
		return criuRelease{}, errors.New("CRIU needs root, and hib runs as a regular user")
	}
	out, err := exec.Command("criu", "--version").Output()
	if err != nil {
		return criuRelease{}, fmt.Errorf("run criu --version: %v", err)
	}
	return parseCRIUVersion(string(out))
}

// capSysAdmin is CAP_SYS_ADMIN from linux/capability.h.
const capSysAdmin = 21

// canCreateNamespaces requires CAP_SYS_ADMIN, which the training process's PID and mount namespaces
// and CRIU both need. A container's root user usually lacks it.
func canCreateNamespaces() error {
	status, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return err
	}
	for _, line := range strings.Split(string(status), "\n") {
		if hex, ok := strings.CutPrefix(line, "CapEff:"); ok {
			caps, err := strconv.ParseUint(strings.TrimSpace(hex), 16, 64)
			if err != nil {
				return fmt.Errorf("read CapEff from /proc/self/status: %v", err)
			}
			if caps&(1<<capSysAdmin) == 0 {
				return errors.New("hib lacks CAP_SYS_ADMIN, as in a container without privileges")
			}
			return nil
		}
	}
	return errors.New("/proc/self/status has no CapEff line")
}

// onRootFilesystem requires each folder to sit on the filesystem mounted at /. The training process
// keeps other mounts, such as /run and /dev/shm, but a restore gives it CRIU's own copies of them,
// not the restore host's. A restored training hook would then miss the new Supervisor's socket in
// the run directory, and write later application checkpoints where hib doesn't look. A folder that
// doesn't exist yet counts as the nearest folder above it that does.
func onRootFilesystem(dirs ...string) error {
	root, err := deviceOf("/")
	if err != nil {
		return err
	}
	for _, dir := range dirs {
		dev, err := deviceOf(dir)
		if err != nil {
			return err
		}
		if dev != root {
			return fmt.Errorf("%s is not on the filesystem mounted at /; the run directory (HIB_RUN_DIR) and --store must be", dir)
		}
	}
	return nil
}

// deviceOf returns the device of path, or of the nearest folder above it that exists.
func deviceOf(path string) (uint64, error) {
	path, err := filepath.Abs(path)
	if err != nil {
		return 0, err
	}
	for {
		var st syscall.Stat_t
		err := syscall.Stat(path, &st)
		if err == nil {
			return uint64(st.Dev), nil
		}
		if !errors.Is(err, fs.ErrNotExist) || path == "/" {
			return 0, fmt.Errorf("stat %s: %w", path, err)
		}
		path = filepath.Dir(path)
	}
}

// hostHasGPU reports whether the NVIDIA driver is loaded.
func hostHasGPU() bool {
	_, err := os.Stat("/proc/driver/nvidia/version")
	return err == nil
}

// criu makes the process snapshot with the criu command.
type criu struct {
	output     string // the training process's output file
	gpuProblem string // why a training process with the GPU open can't be dumped; empty when it can
}

// Dump dumps the training process. CRIU freezes it for the dump and ends it afterwards. hib sends
// no SIGSTOP first: CRIU's CUDA plugin has to talk to the running process to pause CUDA, and the
// training hook wakes on SIGCONT whether or not the process was stopped.
func (c criu) Dump(pid int, root string, deadline time.Time) ([]string, error) {
	if c.gpuProblem != "" && gpuOpen(pid) {
		// criu dump would fail or hang on the GPU, so don't try. The training process keeps
		// waiting in the training hook, and the restore point holds the application checkpoint.
		return nil, fmt.Errorf("the training process uses the GPU, and %s", c.gpuProblem)
	}
	images := filepath.Join(root, imagesDir)
	if err := os.RemoveAll(images); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(images, 0o700); err != nil {
		return nil, err
	}
	log := filepath.Join(root, "criu-dump.log") // outside images, so the manifest doesn't checksum it
	ctx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	dump := exec.CommandContext(ctx, "criu", "dump", "-t", strconv.Itoa(pid), "-D", images, "-o", log, "-v4")
	dump.WaitDelay = time.Second
	out, err := dump.CombinedOutput()
	if ctx.Err() != nil {
		return nil, fmt.Errorf("criu dump didn't finish by %s, the time it had before the checkpoint deadline", deadline.Format(time.TimeOnly))
	}
	if err != nil {
		return nil, fmt.Errorf("criu dump: %v: %s", err, criuReason(log, out))
	}
	// The training process has ended, so its output file no longer changes.
	if err := copyFile(c.output, filepath.Join(root, outputCopy)); err != nil {
		return nil, fmt.Errorf("copy the output file: %w", err)
	}
	var files []string
	err = filepath.WalkDir(images, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		relative, err := filepath.Rel(root, path)
		files = append(files, relative)
		return err
	})
	return append(files, outputCopy), err
}

// gpuOpen reports whether the process has an NVIDIA device open.
func gpuOpen(pid int) bool {
	fds := fmt.Sprintf("/proc/%d/fd", pid)
	entries, err := os.ReadDir(fds)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if target, err := os.Readlink(filepath.Join(fds, entry.Name())); err == nil && strings.HasPrefix(target, "/dev/nvidia") {
			return true
		}
	}
	return false
}

// restoreProcess brings the training process back from the images in root, waiting for SIGCONT. hib
// becomes a subreaper first, so that when criu exits, the kernel hands the restored process to hib.
func restoreProcess(root string) (*os.Process, error) {
	if _, _, errno := syscall.RawSyscall(syscall.SYS_PRCTL, prSetChildSubreaper, 1, 0); errno != 0 {
		return nil, fmt.Errorf("become a subreaper: %v", errno)
	}
	pidFile := filepath.Join(root, "restored.pid")
	os.Remove(pidFile) // a pid file from an earlier restore would name the wrong process
	log := filepath.Join(root, "criu-restore.log")
	// CRIU rebuilds the training process's mount namespace on a bare root: see restoreInRoot.
	bareRoot, err := os.MkdirTemp("", "hib-root-")
	if err != nil {
		return nil, err
	}
	defer os.Remove(bareRoot) // empty here: the bind mount on it lived in restoreInRoot's namespace
	restore := exec.Command("/proc/self/exe", restoreInRootCommand, bareRoot, "criu", "restore", "--root", bareRoot,
		"-D", filepath.Join(root, imagesDir), "--restore-detached", "--pidfile", pidFile, "-o", log, "-v4")
	restore.SysProcAttr = &syscall.SysProcAttr{Cloneflags: syscall.CLONE_NEWNS}
	out, err := restore.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("criu restore: %v: %s", err, criuReason(log, out))
	}
	data, err := os.ReadFile(pidFile)
	if err != nil {
		return nil, fmt.Errorf("read the restored process's PID: %w", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(data)))
	if err != nil {
		return nil, fmt.Errorf("read the restored process's PID from %q", data)
	}
	return os.FindProcess(pid)
}

// restoreInRoot runs in a private mount namespace that hib restore gave it. It binds / onto
// bareRoot, then becomes criu restore. CRIU rebuilds the training process's mounts inside --root,
// so --root must show the files of / with nothing mounted on dev, proc, or sys. --root / fails,
// because the host's own /dev is already mounted there. A bind without MS_REC brings only the /
// filesystem, without the mounts on it. The private namespace keeps the bind out of the host's
// mounts, and it goes away when criu exits. args are bareRoot, then criu's argv.
func restoreInRoot(args []string) int {
	if len(args) < 2 {
		fmt.Fprintln(os.Stderr, "hib: "+restoreInRootCommand+" needs a directory and a command")
		return exitBadCommand
	}
	if err := syscall.Mount("", "/", "", syscall.MS_REC|syscall.MS_PRIVATE, ""); err != nil {
		fmt.Fprintf(os.Stderr, "hib: make the mounts private: %v\n", err)
		return exitFailed
	}
	if err := syscall.Mount("/", args[0], "", syscall.MS_BIND, ""); err != nil {
		fmt.Fprintf(os.Stderr, "hib: bind / onto %s: %v\n", args[0], err)
		return exitFailed
	}
	path, err := exec.LookPath(args[1])
	if err == nil {
		err = syscall.Exec(path, args[1:], os.Environ()) // returns only on failure
	}
	fmt.Fprintf(os.Stderr, "hib: start %s: %v\n", args[1], err)
	return exitFailed
}

// wake sends SIGCONT, which ends the training hook's wait.
func wake(process *os.Process) error {
	if err := process.Signal(syscall.SIGCONT); err != nil {
		return fmt.Errorf("wake the restored training process: %w", err)
	}
	return nil
}

// criuReason quotes CRIU's error lines from its log, or its output when the log has none.
func criuReason(log string, out []byte) string {
	var errs []string
	if data, err := os.ReadFile(log); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			if strings.Contains(line, "Error") {
				errs = append(errs, strings.TrimSpace(line))
			}
		}
	}
	if len(errs) == 0 {
		return strings.TrimSpace(string(out))
	}
	if len(errs) > 3 {
		errs = errs[:3] // the first errors name the cause; later ones follow from it
	}
	return strings.Join(errs, "; ")
}

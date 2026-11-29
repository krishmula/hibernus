//go:build linux

package main

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/krishmula/hibernus/internal/manifest"
)

func TestAsRootTheTrainingProcessIsPID1WithItsOwnProc(t *testing.T) {
	if os.Geteuid() != 0 {
		t.Skip("a PID namespace needs root")
	}
	outputPath := filepath.Join(t.TempDir(), "out.log")
	output, err := os.Create(outputPath)
	if err != nil {
		t.Fatal(err)
	}
	// $$ is the shell's PID in the namespace. /proc/1 is whoever this /proc calls PID 1: the shell
	// with its own /proc, or the host's init with the host's /proc.
	script := `echo $$; cat /proc/1/comm`
	child := trainingProcess(manifest.Command{Argv: []string{"sh", "-c", script}, Cwd: "/"}, "/nonexistent.sock", output, true)
	if err := child.Run(); err != nil {
		t.Fatal(err)
	}
	output.Close()

	got, _ := os.ReadFile(outputPath)
	if want := "1\nsh\n"; string(got) != want {
		t.Errorf("the training process printed %q, want %q", got, want)
	}
	// The host's /proc is untouched: it still names this process by its host PID.
	if self, _ := os.Readlink("/proc/self"); self != strconv.Itoa(os.Getpid()) {
		t.Errorf("after the training process, /proc/self here is %q, want %d", self, os.Getpid())
	}
}

func TestOnlyFoldersOnTheRootFilesystemAllowAProcessSnapshot(t *testing.T) {
	if err := onRootFilesystem("/", "/no/such/folder/yet"); err != nil {
		t.Errorf("a folder under / that doesn't exist yet: %v", err)
	}
	if err := onRootFilesystem("/proc/self"); err == nil {
		t.Error("/proc/self is on procfs, but onRootFilesystem accepted it")
	}
}

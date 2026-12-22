package fingerprint

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/krishmula/hibernus/internal/manifest"
)

func writeProcFile(t *testing.T, root, rel, content string) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestCollectFromGPUHost(t *testing.T) {
	proc := t.TempDir()
	writeProcFile(t, proc, "driver/nvidia/gpus/0000:00:1e.0/information", "Model: \t\t NVIDIA A10G\nIRQ: \t\t 123\n")
	writeProcFile(t, proc, "driver/nvidia/version", "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.54.15  Release Build (dvs-builder)\n")
	writeProcFile(t, proc, "sys/kernel/osrelease", "6.8.0-1015-aws\n")

	got, err := CollectFrom(proc)
	if err != nil {
		t.Fatal(err)
	}
	want := manifest.Fingerprint{
		GPU:    "NVIDIA A10G",
		Driver: "550.54.15",
		Kernel: "6.8.0-1015-aws",
	}
	if got != want {
		t.Fatalf("CollectFrom = %+v, want %+v", got, want)
	}
}

func TestCollectFromCPUOnlyHost(t *testing.T) {
	proc := t.TempDir()
	writeProcFile(t, proc, "sys/kernel/osrelease", "6.8.0-generic\n")

	got, err := CollectFrom(proc)
	if err != nil {
		t.Fatal(err)
	}
	want := manifest.Fingerprint{
		GPU:    None,
		Driver: None,
		Kernel: "6.8.0-generic",
	}
	if got != want {
		t.Fatalf("CollectFrom = %+v, want %+v", got, want)
	}
}

func TestCollectFromUnparseableDriverVersionReturnsError(t *testing.T) {
	proc := t.TempDir()
	writeProcFile(t, proc, "driver/nvidia/version", "unexpected driver text\n")

	_, err := CollectFrom(proc)
	if err == nil || !strings.Contains(err.Error(), "no driver version") {
		t.Fatalf("CollectFrom = %v, want a driver version parse error", err)
	}
}

func TestCollectReturnsCompleteFingerprint(t *testing.T) {
	got, err := Collect()
	if err != nil {
		t.Fatal(err)
	}
	if err := got.Complete(); err != nil {
		t.Fatalf("Collect returned incomplete fingerprint %+v: %v", got, err)
	}
}

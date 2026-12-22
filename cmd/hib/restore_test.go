package main

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/krishmula/hibernus/internal/manifest"
)

var checkpointHost = manifest.Fingerprint{
	GPU: "NVIDIA A10G", Driver: "550.54.15", Kernel: "6.8.0-1015-aws",
}

func useFingerprint(t *testing.T, fp manifest.Fingerprint, err error) {
	t.Helper()
	old := collectFingerprint
	collectFingerprint = func() (manifest.Fingerprint, error) { return fp, err }
	t.Cleanup(func() { collectFingerprint = old })
}

// localRestorePoint writes a v3 restore point at sequence 3, recorded on checkpointHost.
func localRestorePoint(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "process"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "process", "core-1.img"), []byte("snapshot bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "output.log"), []byte("hello\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	files, err := manifest.Describe(root, []string{"process/core-1.img", "output.log"})
	if err != nil {
		t.Fatal(err)
	}
	m := manifest.Manifest{
		SchemaVersion: manifest.SchemaVersion,
		Workload:      "w",
		Sequence:      3,
		CreatedAt:     time.Unix(1700000000, 0).UTC(),
		Fingerprint:   checkpointHost,
		Output:        filepath.Join(t.TempDir(), "w.log"),
		Files:         files,
	}
	if err := manifest.Write(root, m); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestRestoreRefusesAHostWithAnotherDriver(t *testing.T) {
	here := checkpointHost
	here.Driver = "535.183.01"
	useFingerprint(t, here, nil)

	root := localRestorePoint(t)
	if code := restoreCommand([]string{"--store", t.TempDir(), root}); code != exitFailed {
		t.Fatalf("restore on a host with another driver exited %d, want %d", code, exitFailed)
	}
}

func TestRestoreRejectsADamagedProcessSnapshot(t *testing.T) {
	useFingerprint(t, checkpointHost, nil)
	root := localRestorePoint(t)
	if err := os.WriteFile(filepath.Join(root, "process", "core-1.img"), []byte("corrupted byte"), 0o644); err != nil {
		t.Fatal(err)
	}
	m, err := manifest.Load(root)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateRestorePoint(root, m); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("validateRestorePoint on damaged snapshot = %v, want a checksum error", err)
	}
}

func TestTheRefusalNamesEachValueThatDiffers(t *testing.T) {
	here := checkpointHost
	here.Driver = "535.183.01"
	here.Kernel = "6.5.0-generic"
	useFingerprint(t, here, nil)

	_, err := checkFingerprint(manifest.Manifest{Fingerprint: checkpointHost})
	if err == nil {
		t.Fatal("checkFingerprint accepted a host with another driver and kernel")
	}
	for _, want := range []string{"driver: checkpoint host 550.54.15, this host 535.183.01", "kernel: checkpoint host 6.8.0-1015-aws, this host 6.5.0-generic"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("refusal %q does not say %q", err, want)
		}
	}
	if strings.Contains(err.Error(), "gpu:") {
		t.Errorf("refusal %q names the GPU, which matches", err)
	}
}

func TestFingerprintCollectionErrorIsRefused(t *testing.T) {
	useFingerprint(t, manifest.Fingerprint{}, errors.New("broken /proc"))
	if _, err := checkFingerprint(manifest.Manifest{Fingerprint: checkpointHost}); err == nil || !strings.Contains(err.Error(), "collect this host's fingerprint") {
		t.Fatalf("checkFingerprint with collection error = %v, want a collection error", err)
	}
}

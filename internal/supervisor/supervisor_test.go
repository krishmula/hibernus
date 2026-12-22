package supervisor

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/protocol"
)

// shortSocketPath avoids t.TempDir, whose paths on macOS are too long for a socket.
func shortSocketPath(t *testing.T) string {
	dir, err := os.MkdirTemp("", "hib")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	return filepath.Join(dir, "w.sock")
}

// checkpointHost is the host fingerprint used across Supervisor tests.
var checkpointHost = manifest.Fingerprint{
	GPU: "NVIDIA A10G", Driver: "550.54.15", Kernel: "6.8.0-1015-aws",
}

// serve starts a Supervisor on a fresh socket and returns the socket path.
func serve(t *testing.T, sup *Supervisor) string {
	t.Helper()
	path := shortSocketPath(t)
	listener, err := Listen(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	go sup.Serve(listener)
	return path
}

func status(t *testing.T, path string) protocol.StatusReply {
	t.Helper()
	var reply protocol.StatusReply
	if err := protocol.Send(path, protocol.Request{Op: "status"}, &reply); err != nil {
		t.Fatalf("status: %v", err)
	}
	return reply
}

func TestANewWorkloadIsRunningAtSequenceZero(t *testing.T) {
	path := serve(t, New(Config{Workload: "w", Fingerprint: checkpointHost}, false))
	if got := status(t, path); got.State != "Running" || got.Sequence != 0 {
		t.Fatalf("status = %+v, want Running at sequence 0", got)
	}
}

func TestUnknownOpIsRefused(t *testing.T) {
	path := serve(t, New(Config{Workload: "w", Fingerprint: checkpointHost}, false))
	var reply protocol.StatusReply
	err := protocol.Send(path, protocol.Request{Op: "dance"}, &reply)
	if err == nil || err.Error() != `unknown op "dance"` {
		t.Fatalf("unknown op = %v, want a refusal", err)
	}
}

func TestCleanExitFinishesTheWorkload(t *testing.T) {
	sup := New(Config{Workload: "w", Fingerprint: checkpointHost}, false)
	path := serve(t, sup)
	sup.ChildExited(0)
	if got := status(t, path); got.State != "Finished" {
		t.Fatalf("state after a clean exit = %s, want Finished", got.State)
	}
}

func TestListenRefusesALiveSupervisor(t *testing.T) {
	path := serve(t, New(Config{Workload: "w", Fingerprint: checkpointHost}, false))
	second, err := Listen(path)
	if err == nil {
		second.Close()
	}
	if err == nil || !strings.Contains(err.Error(), "already runs") {
		t.Fatalf("a second Listen on a live socket = %v, want a refusal", err)
	}
}

func TestListenReplacesALeftoverSocketFile(t *testing.T) {
	path := shortSocketPath(t)
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	listener, err := Listen(path)
	if err != nil {
		t.Fatalf("Listen over a leftover file: %v", err)
	}
	listener.Close()
}

func TestRestoreSucceededMovesRestoringToRunning(t *testing.T) {
	sup := New(Config{Workload: "w", Store: t.TempDir(), Fingerprint: checkpointHost, Sequence: 3}, true)
	path := serve(t, sup)
	if got := status(t, path); got.State != "Restoring" || got.Sequence != 3 {
		t.Fatalf("status = %+v, want Restoring at sequence 3", got)
	}
	sup.RestoreSucceeded(4242)
	if got := status(t, path); got.State != "Running" || got.Sequence != 3 {
		t.Fatalf("status after RestoreSucceeded = %+v, want Running at sequence 3", got)
	}
}

func TestRestoreFailedMovesRestoringToFailed(t *testing.T) {
	sup := New(Config{Workload: "w", Store: t.TempDir(), Fingerprint: checkpointHost, Sequence: 3}, true)
	path := serve(t, sup)
	sup.RestoreFailed("criu restore: library mismatch")
	got := status(t, path)
	if got.State != "Failed" || got.Error == nil || !strings.Contains(*got.Error, "library mismatch") {
		t.Fatalf("status after RestoreFailed = %+v, want Failed with reason", got)
	}
}

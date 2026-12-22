package supervisor

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/protocol"
)

// requestCheckpoint sends hib checkpoint's request in the background and returns where its answer arrives.
func requestCheckpoint(t *testing.T, path string, deadline time.Duration) <-chan protocol.CheckpointReply {
	t.Helper()
	answer := make(chan protocol.CheckpointReply, 1)
	go func() {
		var reply protocol.CheckpointReply
		if err := protocol.Send(path, protocol.Request{Op: "checkpoint", Deadline: time.Now().Add(deadline)}, &reply); err != nil {
			t.Errorf("hib checkpoint: %v", err)
		}
		answer <- reply
	}()
	return answer
}

func waitForState(t *testing.T, path string, want string) {
	t.Helper()
	for range 200 {
		if status(t, path).State == want {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("state never became %s; it is %s", want, status(t, path).State)
}

func receive(t *testing.T, answer <-chan protocol.CheckpointReply) protocol.CheckpointReply {
	t.Helper()
	select {
	case reply := <-answer:
		return reply
	case <-time.After(5 * time.Second):
		t.Fatal("hib checkpoint got no answer")
		return protocol.CheckpointReply{}
	}
}

func testConfig(t *testing.T, snap Snapshotter) Config {
	t.Helper()
	return Config{
		Workload:    "w",
		Store:       t.TempDir(),
		Snapshot:    snap,
		Output:      "/run/hib/w.log",
		Fingerprint: checkpointHost,
	}
}

// checkpointed returns a Supervisor's socket path after a checkpoint, and the restore point folder.
func checkpointed(t *testing.T) (path, root string) {
	t.Helper()
	snap := newFakeSnapshotter()
	sup := New(testConfig(t, snap), false)
	sup.TrainingProcess(4242)
	path = serve(t, sup)
	reply := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if !reply.OK {
		t.Fatalf("checkpoint failed: %+v", reply)
	}
	return path, reply.Location
}

func TestCheckpointWritesARestorePoint(t *testing.T) {
	snap := newFakeSnapshotter()
	sup := New(testConfig(t, snap), false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	got := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if !got.OK || got.Manifest == nil || got.Manifest.Sequence != 1 {
		t.Fatalf("checkpoint = %+v, want ok at sequence 1", got)
	}
	m, err := manifest.Load(got.Location)
	if err != nil {
		t.Fatal(err)
	}
	if m.Sequence != 1 || m.Fingerprint != checkpointHost || m.Output != "/run/hib/w.log" {
		t.Fatalf("manifest = %+v, want sequence 1, fingerprint %+v, output /run/hib/w.log", m, checkpointHost)
	}
	if err := m.Verify(got.Location); err != nil {
		t.Fatal(err)
	}
}

func TestCheckpointSequenceIncrementsAcrossRestore(t *testing.T) {
	snap := newFakeSnapshotter()
	cfg := testConfig(t, snap)
	cfg.Sequence = 2
	sup := New(cfg, true)
	path := serve(t, sup)
	sup.RestoreSucceeded(4242)

	got := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if !got.OK || got.Manifest == nil || got.Manifest.Sequence != 3 {
		t.Fatalf("checkpoint after restore from sequence 2 = %+v, want sequence 3", got)
	}
	if st := status(t, path); st.State != "Checkpointed" || st.Sequence != 3 {
		t.Fatalf("status = %+v, want Checkpointed at sequence 3", st)
	}
}

func TestCheckpointWithIncompleteFingerprintFails(t *testing.T) {
	snap := newFakeSnapshotter()
	cfg := testConfig(t, snap)
	cfg.Fingerprint.Driver = ""
	sup := New(cfg, false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	got := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if got.OK || !strings.Contains(got.Error, "driver") {
		t.Fatalf("checkpoint with incomplete fingerprint = %+v, want a failure naming driver", got)
	}
}

func TestRequestsDuringACheckpointShareItsAnswer(t *testing.T) {
	snap := newFakeSnapshotter()
	gate := make(chan struct{})
	started := make(chan struct{})
	snap.during = func() {
		close(started)
		<-gate
	}
	sup := New(testConfig(t, snap), false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	first := requestCheckpoint(t, path, 5*time.Second)
	<-started
	second := requestCheckpoint(t, path, 5*time.Second)
	close(gate)

	a, b := receive(t, first), receive(t, second)
	if !a.OK || b.Location != a.Location {
		t.Fatalf("the two requests got %+v and %+v, want the same restore point", a, b)
	}
}

func TestStatusAfterACheckpointReportsTheRestorePoint(t *testing.T) {
	path, root := checkpointed(t)
	if got := status(t, path); got.State != "Checkpointed" || got.Sequence != 1 || got.Location == nil || *got.Location != root {
		t.Fatalf("status after the checkpoint = %+v, want Checkpointed at sequence 1, %s", got, root)
	}
}

func TestCheckpointAfterACheckpointReturnsTheSameRestorePoint(t *testing.T) {
	path, root := checkpointed(t)
	if late := receive(t, requestCheckpoint(t, path, 5*time.Second)); !late.OK || late.Location != root {
		t.Fatalf("a request after Checkpointed got %+v, want the restore point at %s", late, root)
	}
}

func TestCheckpointFailsAtTheDeadline(t *testing.T) {
	snap := newFakeSnapshotter()
	snap.hang = true
	cfg := testConfig(t, snap)
	sup := New(cfg, false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	answer := receive(t, requestCheckpoint(t, path, 300*time.Millisecond))
	if answer.OK || answer.State != "Failed" {
		t.Fatalf("checkpoint with stuck dump = %+v, want Failed", answer)
	}
	if got := status(t, path); got.State != "Failed" || got.Error == nil {
		t.Fatalf("status after the deadline = %+v, want Failed with an error", got)
	}
	// No manifest should be left in the store.
	matches, _ := filepath.Glob(filepath.Join(cfg.Store, "w", "*", manifest.FileName))
	if len(matches) != 0 {
		t.Fatalf("found manifests after failed checkpoint: %v", matches)
	}
}

func TestCheckpointAfterTrainingFinished(t *testing.T) {
	sup := New(testConfig(t, newFakeSnapshotter()), false)
	path := serve(t, sup)
	sup.ChildExited(0)
	if got := receive(t, requestCheckpoint(t, path, 5*time.Second)); got.OK || got.State != "Finished" {
		t.Fatalf("checkpoint after training finished = %+v, want Finished", got)
	}
}

func TestRestoreSucceededBeginsAQueuedCheckpoint(t *testing.T) {
	snap := newFakeSnapshotter()
	cfg := testConfig(t, snap)
	cfg.Sequence = 4
	sup := New(cfg, true)
	path := serve(t, sup)

	answer := requestCheckpoint(t, path, 5*time.Second)
	time.Sleep(50 * time.Millisecond)
	if got := status(t, path); got.State != "Restoring" {
		t.Fatalf("a checkpoint during Restoring moved the state to %s", got.State)
	}

	sup.RestoreSucceeded(4242)
	if got := receive(t, answer); !got.OK || got.Manifest == nil || got.Manifest.Sequence != 5 {
		t.Fatalf("queued checkpoint = %+v, want ok at sequence 5", got)
	}
}

func TestRestoreFailedFailsAQueuedCheckpoint(t *testing.T) {
	sup := New(testConfig(t, newFakeSnapshotter()), true)
	path := serve(t, sup)

	answer := requestCheckpoint(t, path, 5*time.Second)
	time.Sleep(50 * time.Millisecond)
	sup.RestoreFailed("criu restore failed")

	if got := receive(t, answer); got.OK || got.State != "Failed" || !strings.Contains(got.Error, "criu restore failed") {
		t.Fatalf("queued checkpoint after RestoreFailed = %+v, want Failed", got)
	}
}

func TestGiveUpAt(t *testing.T) {
	now := time.Date(2026, 11, 16, 10, 0, 0, 0, time.UTC)
	tests := []struct {
		left time.Duration
		want time.Duration
	}{
		{90 * time.Second, 85 * time.Second},
		{10 * time.Second, 9 * time.Second},
		{-time.Second, -time.Second},
	}
	for _, tt := range tests {
		if got := giveUpAt(now, now.Add(tt.left)).Sub(now); got != tt.want {
			t.Errorf("giveUpAt with %v left = now + %v, want now + %v", tt.left, got, tt.want)
		}
	}
}

// unused helper check: ensure os is referenced when verifying files.
var _ = os.Stat

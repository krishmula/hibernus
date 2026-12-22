package supervisor

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/krishmula/hibernus/internal/manifest"
)

// fakeSnapshotter stands in for CRIU. It writes one image file and the output file, as the real
// one does, and records which process it was asked to dump.
type fakeSnapshotter struct {
	err    error
	hang   bool   // block until the deadline, as a stuck criu dump would
	during func() // runs inside Dump, as CRIU ending the training process would
	pid    chan int
	body   string // optional custom image content
}

func newFakeSnapshotter() *fakeSnapshotter { return &fakeSnapshotter{pid: make(chan int, 1)} }

func (f *fakeSnapshotter) Dump(pid int, root string, deadline time.Time) ([]string, error) {
	select {
	case f.pid <- pid:
	default:
	}
	if f.hang {
		time.Sleep(time.Until(deadline))
		return nil, errors.New("criu dump didn't finish in time")
	}
	if f.during != nil {
		f.during()
	}
	if f.err != nil {
		return nil, f.err
	}
	if err := os.MkdirAll(filepath.Join(root, "process"), 0o755); err != nil {
		return nil, err
	}
	files := []string{filepath.Join("process", "core-1.img"), "output.log"}
	for _, file := range files {
		content := file
		if f.body != "" && strings.HasSuffix(file, ".img") {
			content = f.body
		}
		if err := os.WriteFile(filepath.Join(root, file), []byte(content), 0o644); err != nil {
			return nil, err
		}
	}
	return files, nil
}

func TestCheckpointCapturesTheProcessSnapshot(t *testing.T) {
	snap := newFakeSnapshotter()
	sup := New(testConfig(t, snap), false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	reply := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if !reply.OK {
		t.Fatalf("the checkpoint failed: %+v", reply)
	}
	if pid := <-snap.pid; pid != 4242 {
		t.Errorf("dumped process %d, want the training process 4242", pid)
	}
	m, err := manifest.Load(reply.Location)
	if err != nil {
		t.Fatal(err)
	}
	var paths []string
	for _, f := range m.Files {
		paths = append(paths, f.Path)
	}
	if !slices.Equal(paths, []string{"process/core-1.img", "output.log"}) {
		t.Errorf("manifest files = %v, want image and output.log", paths)
	}
	if m.Output != "/run/hib/w.log" {
		t.Errorf("the manifest records output %q, want /run/hib/w.log", m.Output)
	}
}

func TestAFailedProcessSnapshotFailsTheCheckpointAndWritesNoManifest(t *testing.T) {
	snap := newFakeSnapshotter()
	snap.err = errors.New("criu dump: mnt: unsupported")
	cfg := testConfig(t, snap)
	sup := New(cfg, false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	reply := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if reply.OK || reply.State != "Failed" || !strings.Contains(reply.Error, "criu dump: mnt: unsupported") {
		t.Fatalf("checkpoint = %+v, want Failed with CRIU's reason", reply)
	}
	matches, _ := filepath.Glob(filepath.Join(cfg.Store, "w", "*", manifest.FileName))
	if len(matches) != 0 {
		t.Fatalf("found manifests after a failed dump: %v", matches)
	}
}

func TestTheTrainingProcessEndingDuringTheDumpIsNotAFailure(t *testing.T) {
	snap := newFakeSnapshotter()
	sup := New(testConfig(t, snap), false)
	sup.TrainingProcess(4242)
	snap.during = func() { sup.ChildExited(137) } // CRIU kills the training process after the dump
	path := serve(t, sup)

	reply := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if !reply.OK {
		t.Fatalf("checkpoint = %+v, want ok", reply)
	}
	if !sup.Checkpointed() {
		t.Error("the workload is not Checkpointed")
	}
}

func TestWithoutASnapshotterTheCheckpointFailsWithTheReason(t *testing.T) {
	cfg := testConfig(t, nil)
	cfg.NoSnapshot = "criu is not installed"
	sup := New(cfg, false)
	sup.TrainingProcess(4242)
	path := serve(t, sup)

	reply := receive(t, requestCheckpoint(t, path, 5*time.Second))
	if reply.OK || reply.State != "Failed" || !strings.Contains(reply.Error, "criu is not installed") {
		t.Fatalf("checkpoint without snapshotter = %+v, want Failed naming why", reply)
	}
}

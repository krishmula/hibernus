package supervisor

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/krishmula/hibernus/internal/layout"
	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/protocol"
	"github.com/krishmula/hibernus/internal/store"
)

// defaultDeadline applies when a checkpoint request carries no deadline.
const defaultDeadline = 90 * time.Second

// maxGiveUpMargin caps how long before the deadline the Supervisor gives up on a checkpoint.
const maxGiveUpMargin = 5 * time.Second

// retryWait is how long the first retry of a failed upload waits. It doubles up to maxRetryWait.
// A variable so tests can shorten it.
var retryWait = 500 * time.Millisecond

const maxRetryWait = 5 * time.Second

// attempt is one checkpoint. Every hib checkpoint that arrives while it runs waits for the same answer.
type attempt struct {
	root      string        // local restore point folder
	sequence  int           // per-workload checkpoint sequence for this attempt
	attemptID string        // unique attempt suffix (timestamp + random hex)
	deadline  time.Time     // when the attempt gives up; dump and upload contexts end then
	done      chan struct{} // closed once result is set
	result    protocol.CheckpointReply
}

func newAttempt() *attempt {
	return &attempt{done: make(chan struct{})}
}

// resolve sets the answer once. Later calls do nothing.
func (a *attempt) resolve(result protocol.CheckpointReply) {
	select {
	case <-a.done:
		return
	default:
	}
	a.result = result
	close(a.done)
}

// checkpoint handles one hib checkpoint request and waits for its answer.
func (s *Supervisor) checkpoint(deadline time.Time) protocol.CheckpointReply {
	// Start a checkpoint attempt or join the one already underway.
	a := s.join(deadline)
	<-a.done
	return a.result
}

// join returns the attempt this request waits for. It starts one when none runs.
func (s *Supervisor) join(deadline time.Time) *attempt {
	s.mu.Lock()
	defer s.mu.Unlock()

	switch s.state {
	case Finished:
		return answered(protocol.CheckpointReply{State: string(Finished), Error: "training already finished"})
	case Failed:
		return answered(protocol.CheckpointReply{State: string(Failed), Error: s.err})
	case Checkpointing, Checkpointed:
		// Wait for the checkpoint in progress, or get the answer of the one that finished.
	case Running:
		// Switch state before any checkpoint work, so a second request joins this one.
		s.state = Checkpointing
		s.startAttempt(deadline)
		s.beginCapture(s.attempt)
	case Restoring:
		// Queue the checkpoint. RestoreSucceeded begins it when Restoring ends.
		if s.attempt == nil {
			s.startAttempt(deadline)
		}
	}
	return s.attempt
}

// answered returns an attempt that already holds its answer, for a request the Supervisor answers at once.
func answered(reply protocol.CheckpointReply) *attempt {
	a := newAttempt()
	a.resolve(reply)
	return a
}

// startAttempt makes a new attempt and sets a timer that gives up on it near the deadline.
func (s *Supervisor) startAttempt(deadline time.Time) {
	now := time.Now()
	if deadline.IsZero() {
		deadline = now.Add(defaultDeadline)
	}
	a := newAttempt()
	a.deadline = giveUpAt(now, deadline)
	s.attempt = a
	time.AfterFunc(a.deadline.Sub(now), func() { s.giveUp(a) })
}

// giveUpAt keeps a tenth of the time left, at most maxGiveUpMargin, so the answer reaches the
// Disruption handler before its deadline.
func giveUpAt(now, deadline time.Time) time.Time {
	margin := min(deadline.Sub(now)/10, maxGiveUpMargin)
	return deadline.Add(-max(margin, 0))
}

func (s *Supervisor) giveUp(a *attempt) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if a != s.attempt {
		return
	}
	select {
	case <-a.done:
		return
	default:
	}
	if s.state == Restoring {
		// The restore itself goes on. Only this checkpoint request fails.
		s.attempt = nil
		a.resolve(protocol.CheckpointReply{State: string(Restoring), Error: "the deadline arrived before the restore finished"})
		return
	}
	s.fail("the deadline arrived before the restore point was written")
}

// beginCapture prepares the restore point folder and starts the process snapshot in the background.
// Must be called with s.mu held.
func (s *Supervisor) beginCapture(a *attempt) {
	if s.cfg.Snapshot == nil {
		reason := s.cfg.NoSnapshot
		if reason == "" {
			reason = "this host cannot make a process snapshot"
		}
		s.fail(reason)
		return
	}
	if s.pid == 0 {
		s.fail("no training process is running")
		return
	}
	if err := s.cfg.Fingerprint.Complete(); err != nil {
		s.fail(err.Error())
		return
	}

	nextSeq := s.sequence + 1
	attemptID := layout.NewAttempt(time.Now())
	root := layout.LocalDir(s.cfg.Store, s.cfg.Workload, nextSeq, attemptID)
	if err := prepareFolder(root); err != nil {
		s.fail("make the restore point folder: " + err.Error())
		return
	}
	a.root = root
	a.sequence = nextSeq
	a.attemptID = attemptID
	s.finishing = true
	s.work.Add(1)
	go s.dump(a, s.pid)
}

// prepareFolder creates the restore point folder and removes any stale manifest from it.
func prepareFolder(root string) error {
	if err := os.MkdirAll(root, 0o755); err != nil {
		return err
	}
	if err := os.Remove(filepath.Join(root, manifest.FileName)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return nil
}

// dump captures the process snapshot, verifies and writes the manifest, and publishes to remote if configured.
func (s *Supervisor) dump(a *attempt, pid int) {
	defer s.work.Done()
	files, err := s.cfg.Snapshot.Dump(pid, a.root, a.deadline)
	var m manifest.Manifest
	if err == nil {
		m, err = s.writeManifest(a, files)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.finishing = false
	if s.state != Checkpointing || s.attempt != a {
		// The deadline passed during the dump, so remove any manifest we may have written.
		os.Remove(filepath.Join(a.root, manifest.FileName))
		return
	}
	if err != nil {
		os.Remove(filepath.Join(a.root, manifest.FileName))
		s.fail("make the process snapshot: " + err.Error())
		return
	}
	if s.cfg.Remote == nil {
		s.markCheckpointed(a, a.root, m)
		return
	}
	rp := layout.RestorePoint{Bucket: s.cfg.Remote.Bucket, Workload: m.Workload, Sequence: m.Sequence, Attempt: a.attemptID}
	s.finishing = true
	s.work.Add(1)
	go s.publish(a, rp, m)
}

// markCheckpointed records a finished restore point and answers every hib checkpoint that waits.
func (s *Supervisor) markCheckpointed(a *attempt, location string, m manifest.Manifest) {
	s.sequence = m.Sequence
	s.state = Checkpointed
	a.resolve(protocol.CheckpointReply{OK: true, Location: location, Manifest: &m})
}

// publish uploads the attempt's restore point to the remote as rp, and then finishes or fails the
// checkpoint. It runs without the lock: an upload can take minutes, and meanwhile hib status and
// the deadline timer need the lock.
func (s *Supervisor) publish(a *attempt, rp layout.RestorePoint, m manifest.Manifest) {
	defer s.work.Done()
	ctx, cancel := context.WithDeadline(context.Background(), a.deadline)
	defer cancel()
	err := publishWithRetry(ctx, s.cfg.Remote.Store, a.root, rp.Attempt)

	s.mu.Lock()
	defer s.mu.Unlock()
	s.finishing = false
	if s.state != Checkpointing || s.attempt != a {
		if err != nil {
			os.Remove(filepath.Join(a.root, manifest.FileName))
		}
		return // the deadline passed during the upload, and the attempt already failed
	}
	switch {
	case err == nil:
		s.markCheckpointed(a, rp.S3URL(), m)
	case ctx.Err() != nil:
		os.Remove(filepath.Join(a.root, manifest.FileName))
		s.fail("the deadline arrived before the restore point was uploaded: " + err.Error())
	default:
		os.Remove(filepath.Join(a.root, manifest.FileName))
		s.fail("publish the restore point: " + err.Error())
	}
}

// publishWithRetry publishes until it works, the context ends, or an error comes that waiting
// cannot fix, such as a wrong credential. Publish is safe to repeat: a file that is already stored
// with the same content is accepted.
func publishWithRetry(ctx context.Context, st store.Store, root, attempt string) error {
	wait := retryWait
	for {
		err := store.Publish(ctx, st, root, attempt)
		if err == nil || store.Permanent(err) || ctx.Err() != nil {
			return err
		}
		select {
		case <-time.After(wait):
		case <-ctx.Done():
			return fmt.Errorf("%w (the last upload error: %v)", ctx.Err(), err)
		}
		wait = min(wait*2, maxRetryWait)
	}
}

func (s *Supervisor) writeManifest(a *attempt, snapshotFiles []string) (manifest.Manifest, error) {
	if len(snapshotFiles) == 0 {
		return manifest.Manifest{}, errors.New("the process snapshot wrote no files")
	}
	files, err := manifest.Describe(a.root, snapshotFiles)
	if err != nil {
		return manifest.Manifest{}, err
	}
	m := manifest.Manifest{
		SchemaVersion: manifest.SchemaVersion,
		Workload:      s.cfg.Workload,
		Sequence:      a.sequence,
		CreatedAt:     time.Now().UTC().Truncate(time.Second),
		Fingerprint:   s.cfg.Fingerprint,
		Output:        s.cfg.Output,
		Files:         files,
	}
	if err := m.Verify(a.root); err != nil {
		return manifest.Manifest{}, err
	}
	return m, manifest.Write(a.root, m)
}

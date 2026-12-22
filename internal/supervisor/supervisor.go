// Package supervisor holds a workload's state and answers messages on its socket.
package supervisor

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/protocol"
	"github.com/krishmula/hibernus/internal/store"
)

// maxSocketPath stays under the smallest limit Unix systems put on a socket's path (104 bytes on macOS).
const maxSocketPath = 100

// Config is what a Supervisor knows about its workload from the start.
type Config struct {
	Workload string
	Store    string // the folder that holds restore points, one subfolder per workload

	// Remote is where a checkpoint is published before it counts as done. Nil means the restore
	// point stays in Store, and a checkpoint is done as soon as its manifest is written.
	Remote *Remote

	// Snapshot makes the process snapshot. Nil means this host cannot checkpoint, and NoSnapshot
	// says why.
	Snapshot   Snapshotter
	NoSnapshot string
	// Output is the file the training process writes to. The manifest records it, so that a
	// restore can put the file back where CRIU expects it.
	Output string
	// Fingerprint is this host's compatibility fingerprint, recorded in each manifest.
	Fingerprint manifest.Fingerprint
	// Sequence is the last completed checkpoint sequence of this workload: 0 on a fresh run, or
	// the restored manifest's sequence on a restore.
	Sequence int
}

// Snapshotter makes the process snapshot of the training process.
type Snapshotter interface {
	// Dump writes the training process's process snapshot into the restore point folder root,
	// and gives up at deadline. The training process ends. Dump returns the files it wrote,
	// relative to root.
	Dump(pid int, root string, deadline time.Time) ([]string, error)
}

// Remote is durable storage for restore points: an S3 bucket.
type Remote struct {
	Store  store.Store
	Bucket string // names the published restore point in what hib checkpoint prints
}

type Supervisor struct {
	cfg Config

	// mu guards the fields in this block. handle, join, ChildExited, RestoreSucceeded,
	// RestoreFailed, giveUp, dump, and publish take it, and every method they call runs with it
	// already held.
	mu        sync.Mutex
	state     State
	sequence  int
	attempt   *attempt // the latest checkpoint, in progress or finished
	err       string   // why the workload Failed
	pid       int      // the training process, for the process snapshot
	finishing bool     // the process snapshot or the upload runs; the training process may already be gone

	work sync.WaitGroup // dumps and uploads in flight, so hib run/restore doesn't exit under one
}

// New makes a Supervisor. With restoring false, it starts in Running. With restoring true, it
// starts in Restoring until RestoreSucceeded or RestoreFailed is called.
func New(cfg Config, restoring bool) *Supervisor {
	s := &Supervisor{
		cfg:      cfg,
		state:    Running,
		sequence: cfg.Sequence,
	}
	if restoring {
		s.state = Restoring
	}
	return s
}

// TrainingProcess tells the Supervisor which process to put in the process snapshot.
func (s *Supervisor) TrainingProcess(pid int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.pid = pid
}

// RestoreSucceeded moves a restoring Supervisor to Running and records the restored process's PID.
// If a hib checkpoint arrived while Restoring, it begins the checkpoint immediately.
func (s *Supervisor) RestoreSucceeded(pid int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state != Restoring {
		return
	}
	s.pid = pid
	if s.attempt != nil {
		s.state = Checkpointing
		s.beginCapture(s.attempt)
		return
	}
	s.state = Running
}

// RestoreFailed moves a restoring Supervisor to Failed and answers any queued hib checkpoint.
func (s *Supervisor) RestoreFailed(reason string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state != Restoring {
		return
	}
	s.fail(reason)
}

// Checkpointed reports whether the workload's latest checkpoint finished.
func (s *Supervisor) Checkpointed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state == Checkpointed
}

// Settle waits for a dump or upload in flight. hib run and hib restore call it after the training
// process exits, so they don't leave while an upload still runs.
func (s *Supervisor) Settle() { s.work.Wait() }

func (s *Supervisor) ChildExited(code int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.finishing {
		// CRIU ends the training process when it dumps it, and an upload can outlast the process.
		// Either way, dump or publish decides the state when it ends.
		return
	}
	next := afterChildExit(s.state, code)
	if next == Failed && s.state != Failed {
		s.fail(fmt.Sprintf("the training process exited with code %d", code))
		return
	}
	s.state = next
}

// fail moves to Failed and answers every hib checkpoint that waits.
func (s *Supervisor) fail(reason string) {
	s.state = Failed
	s.err = reason
	if s.attempt != nil {
		s.attempt.resolve(protocol.CheckpointReply{State: string(Failed), Error: reason})
	}
}

// Listen opens the workload's socket. It refuses if another Supervisor already answers there,
// and it removes a socket file that a crashed Supervisor left behind.
func Listen(path string) (net.Listener, error) {
	if len(path) > maxSocketPath {
		return nil, fmt.Errorf("socket path %s is too long; set HIB_RUN_DIR to a shorter folder", path)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	if conn, err := net.Dial("unix", path); err == nil {
		conn.Close()
		return nil, fmt.Errorf("a Supervisor already runs at %s", path)
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return net.Listen("unix", path)
}

// Serve answers connections until the listener closes. Then it waits for open connections to end,
// so that each waiting hib checkpoint gets its answer.
func (s *Supervisor) Serve(listener net.Listener) {
	var conns sync.WaitGroup
	defer conns.Wait()
	for {
		conn, err := listener.Accept()
		if err != nil {
			return
		}
		conns.Add(1)
		go func() {
			defer conns.Done()
			s.serveConn(conn)
		}()
	}
}

func (s *Supervisor) serveConn(conn net.Conn) {
	defer conn.Close()
	scanner := bufio.NewScanner(conn)
	encoder := json.NewEncoder(conn)
	for scanner.Scan() {
		var req protocol.Request
		var reply any
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
			reply = protocol.Refusal{Reason: "bad message: " + err.Error()}
		} else {
			reply = s.handle(req)
		}
		if reply == nil {
			continue
		}
		if err := encoder.Encode(reply); err != nil {
			return
		}
	}
}

// handle answers one message.
func (s *Supervisor) handle(req protocol.Request) any {
	if req.Op == protocol.OpCheckpoint {
		// It waits until the checkpoint ends, so it must not hold the lock while it waits.
		return s.checkpoint(req.Deadline)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	switch req.Op {
	case protocol.OpStatus:
		return s.status()
	default:
		return protocol.Refusal{Reason: fmt.Sprintf("unknown op %q", req.Op)}
	}
}

// status copies the fields it reports, because the reply is sent after s.mu is released.
func (s *Supervisor) status() protocol.StatusReply {
	reply := protocol.StatusReply{State: string(s.state), Sequence: s.sequence}
	if s.state == Checkpointed {
		location := s.attempt.result.Location
		reply.Location = &location
	}
	if s.err != "" {
		reason := s.err
		reply.Error = &reason
	}
	return reply
}

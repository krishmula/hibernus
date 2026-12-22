package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/krishmula/hibernus/internal/manifest"
	"github.com/krishmula/hibernus/internal/supervisor"
)

const restoreUsage = "usage: hib restore [--store <folder>] <folder | s3://<bucket>/<workload>/ckpt-<N>-<attempt>/ | s3://<bucket>/<workload>/>\n"

func restoreCommand(args []string) int {
	flags := flag.NewFlagSet("restore", flag.ContinueOnError)
	flags.Usage = func() { fmt.Fprint(os.Stderr, restoreUsage) }
	store := storeFlag(flags)
	if code, ok := parseFlags(flags, args); !ok {
		return code
	}
	if flags.NArg() != 1 {
		fmt.Fprint(os.Stderr, "hib restore: give exactly one restore point location\n"+restoreUsage)
		return exitBadCommand
	}

	storeDir, err := filepath.Abs(*store)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}
	// An s3:// location is downloaded and verified into the store folder first. After that, a
	// restore from S3 is a restore from a local folder.
	root, remote, err := locateRestorePoint(context.Background(), flags.Arg(0), storeDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}
	m, err := manifest.Load(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}
	if err := validateRestorePoint(root, m); err != nil {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}
	here, err := checkFingerprint(m)
	if err != nil {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}

	cfg := supervisor.Config{
		Workload:    m.Workload,
		Store:       storeDir,
		Remote:      remote,
		Output:      m.Output,
		Fingerprint: here,
		Sequence:    m.Sequence,
	}
	cfg.Snapshot, cfg.NoSnapshot = processSnapshotter(cfg.Output, cfg.Store)
	code, err := superviseSnapshot(cfg, root, m)
	if err != nil && !errors.Is(err, errCanceled) {
		fmt.Fprintf(os.Stderr, "hib restore: %v\n", err)
		return exitFailed
	}
	return code
}

// validateRestorePoint checks the manifest metadata and verifies every process snapshot file before
// touching CRIU or the workload's output file.
func validateRestorePoint(root string, m manifest.Manifest) error {
	if !validWorkloadName.MatchString(m.Workload) {
		return fmt.Errorf("the manifest names workload %q, which is not a valid name", m.Workload)
	}
	if m.Output == "" {
		return errors.New("the manifest records no output file for the process snapshot")
	}
	if err := m.Verify(root); err != nil {
		return fmt.Errorf("process snapshot verification failed: %w", err)
	}
	return nil
}

// checkFingerprint collects this host's fingerprint directly in Go and refuses the restore if any
// field differs from the checkpoint host's.
func checkFingerprint(m manifest.Manifest) (manifest.Fingerprint, error) {
	if err := m.Fingerprint.Complete(); err != nil {
		return manifest.Fingerprint{}, fmt.Errorf("the manifest: %w", err)
	}
	here, err := collectFingerprint()
	if err != nil {
		return manifest.Fingerprint{}, fmt.Errorf("collect this host's fingerprint: %w", err)
	}
	if err := here.Complete(); err != nil {
		return manifest.Fingerprint{}, fmt.Errorf("this host: %w", err)
	}
	if diffs := manifest.Differences(m.Fingerprint, here); len(diffs) > 0 {
		return manifest.Fingerprint{}, fmt.Errorf("this host does not match the checkpoint host:\n  %s", strings.Join(diffs, "\n  "))
	}
	return here, nil
}

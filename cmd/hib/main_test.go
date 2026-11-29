package main

import (
	"os"
	"testing"
)

// TestMain lets the test binary stand in for hib when isolate starts it as /proc/self/exe.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && (os.Args[1] == startTrainingProcessCommand || os.Args[1] == restoreInRootCommand) {
		os.Exit(dispatch(os.Args[1:]))
	}
	os.Exit(m.Run())
}

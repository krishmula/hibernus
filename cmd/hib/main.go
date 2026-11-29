package main

import (
	"fmt"
	"os"
)

const (
	exitOK           = 0
	exitFailed       = 1
	exitBadCommand   = 2
	exitNoSupervisor = 3
	exitFinished     = 4
)

// startTrainingProcessCommand is internal and missing from usage. On Linux, hib run starts the
// training process through it, so it can set up the training process's namespaces first.
const startTrainingProcessCommand = "_start-training-process"

// restoreInRootCommand is internal too. hib restore runs criu restore through it, on a bare copy of /.
const restoreInRootCommand = "_restore-in-root"

const usage = `usage: hib <command> [flags]

commands:
  run [--workload <name>] [--store <folder>] [--remote s3://<bucket>] <command> [args...]
                      start a workload under a Supervisor; --remote publishes each restore point
                      to an S3 bucket
  checkpoint [--workload <name>] [--deadline <90s | 2026-11-16T10:02:00Z>]
                      checkpoint a running workload and print the restore point location
  status [--workload <name>]
                      show a workload's state
  restore [--store <folder>] <folder | s3://<bucket>/<workload>/step-<K>-<attempt>/ | s3://<bucket>/<workload>/>
                      restore a workload from a restore point; an s3:// location is downloaded and
                      verified first, and s3://<bucket>/<workload>/ means the newest restore point
                      that is complete
`

func main() {
	os.Exit(dispatch(os.Args[1:]))
}

func dispatch(args []string) int {
	if len(args) == 0 {
		fmt.Fprint(os.Stderr, usage)
		return exitBadCommand
	}

	switch command := args[0]; command {
	case "run":
		return runCommand(args[1:])
	case "status":
		return statusCommand(args[1:])
	case "checkpoint":
		return checkpointCommand(args[1:])
	case "restore":
		return restoreCommand(args[1:])
	case startTrainingProcessCommand:
		return startTrainingProcess(args[1:])
	case restoreInRootCommand:
		return restoreInRoot(args[1:])
	case "help", "-h", "--help":
		fmt.Print(usage)
		return exitOK
	default:
		fmt.Fprintf(os.Stderr, "hib: unknown command %q\n\n%s", command, usage)
		return exitBadCommand
	}
}

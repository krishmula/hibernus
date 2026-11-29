package main

import (
	"sort"
	"strconv"
	"strings"
)

// keptMounts are the mounts the training process keeps from the host's. Its mount namespace starts
// as a copy of every host mount, and CRIU can't dump many of them, such as snap packages (squashfs),
// the EFI partition (vfat), and extra disks. These are the ones the training process needs, and CRIU
// can dump and restore all of them on any host.
var keptMounts = map[string]bool{
	"/":              true, // python, the venv, the training script, the run directory
	"/proc":          true, // its own, mounted in its PID namespace
	"/dev":           true, // /dev/null and the GPU's device files
	"/dev/shm":       true, // PyTorch shares memory through it
	"/dev/pts":       true,
	"/sys":           true, // CUDA reads the GPU's PCI details here
	"/sys/fs/cgroup": true,
	"/run":           true,
}

// mountsToDrop reads a mountinfo table and returns the mount points not in keptMounts, deepest
// first, so that each mount goes before the mount it sits on.
func mountsToDrop(mountinfo string) []string {
	var drop []string
	for _, line := range strings.Split(mountinfo, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 5 {
			continue
		}
		if point := unescapeMountPoint(fields[4]); !keptMounts[point] {
			drop = append(drop, point)
		}
	}
	sort.SliceStable(drop, func(i, j int) bool {
		return strings.Count(drop[i], "/") > strings.Count(drop[j], "/")
	})
	return drop
}

// unescapeMountPoint undoes mountinfo's octal escapes, such as \040 for a space.
func unescapeMountPoint(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+3 < len(s) {
			if n, err := strconv.ParseUint(s[i+1:i+4], 8, 8); err == nil {
				b.WriteByte(byte(n))
				i += 3
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

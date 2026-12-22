// Package fingerprint collects a host's compatibility fingerprint directly in Go, without calling
// into the training process.
package fingerprint

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/krishmula/hibernus/internal/manifest"
)

// None marks a value the host lacks, such as the GPU and driver on a host without an NVIDIA GPU.
const None = "none"

// driverVersion matches the version number in /proc/driver/nvidia/version, such as:
// "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.54.15  Release Build ...".
var driverVersion = regexp.MustCompile(`Kernel Module.*?\s(\d+\.\d+(?:\.\d+)?)\s`)

// Collect reads the current host's GPU model, NVIDIA driver version, and kernel release.
func Collect() (manifest.Fingerprint, error) {
	return collect("/proc", true)
}

// CollectFrom reads the fingerprint from a given /proc root, without falling back to uname.
// Tests use it to check parsing against fixture files on any OS.
func CollectFrom(proc string) (manifest.Fingerprint, error) {
	return collect(proc, false)
}

func collect(proc string, allowUname bool) (manifest.Fingerprint, error) {
	gpu, err := readGPU(proc)
	if err != nil {
		return manifest.Fingerprint{}, err
	}
	driver, err := readDriver(proc)
	if err != nil {
		return manifest.Fingerprint{}, err
	}
	kernel, err := readKernel(proc, allowUname)
	if err != nil {
		return manifest.Fingerprint{}, err
	}
	return manifest.Fingerprint{
		GPU:    gpu,
		Driver: driver,
		Kernel: kernel,
	}, nil
}

func readGPU(proc string) (string, error) {
	matches, err := filepath.Glob(filepath.Join(proc, "driver", "nvidia", "gpus", "*", "information"))
	if err != nil {
		return "", err
	}
	sort.Strings(matches)
	var models []string
	for _, path := range matches {
		data, err := os.ReadFile(path)
		if err != nil {
			return "", err
		}
		for _, line := range strings.Split(string(data), "\n") {
			key, value, ok := strings.Cut(line, ":")
			if ok && strings.TrimSpace(key) == "Model" {
				if model := strings.TrimSpace(value); model != "" {
					models = append(models, model)
				}
			}
		}
	}
	if len(models) == 0 {
		return None, nil
	}
	return strings.Join(models, ", "), nil
}

func readDriver(proc string) (string, error) {
	path := filepath.Join(proc, "driver", "nvidia", "version")
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return None, nil
	}
	if err != nil {
		return "", err
	}
	match := driverVersion.FindStringSubmatch(string(data))
	if match == nil {
		return "", fmt.Errorf("no driver version in %s: %q", path, strings.TrimSpace(string(data)))
	}
	return match[1], nil
}

func readKernel(proc string, allowUname bool) (string, error) {
	path := filepath.Join(proc, "sys", "kernel", "osrelease")
	data, err := os.ReadFile(path)
	if err == nil {
		if rel := strings.TrimSpace(string(data)); rel != "" {
			return rel, nil
		}
		return None, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	if !allowUname {
		return None, nil
	}
	out, err := exec.Command("uname", "-r").Output()
	if err != nil {
		return None, nil
	}
	if rel := strings.TrimSpace(string(out)); rel != "" {
		return rel, nil
	}
	return None, nil
}

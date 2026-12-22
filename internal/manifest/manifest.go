// Package manifest reads and writes manifest.json, the file that describes a restore point.
package manifest

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	FileName      = "manifest.json"
	SchemaVersion = 3
)

// Manifest describes one complete restore point holding a verified process snapshot.
type Manifest struct {
	SchemaVersion int         `json:"schema_version"`
	Workload      string      `json:"workload"`
	Sequence      int         `json:"sequence"`
	CreatedAt     time.Time   `json:"created_at"`
	Fingerprint   Fingerprint `json:"fingerprint"`
	// Output is where the training process wrote its output on the checkpoint host. CRIU reopens
	// the file by that path, so a restore puts output.log back there.
	Output string `json:"output"`
	Files  []File `json:"files"`
}

// Fingerprint describes the host hardware and kernel where the process snapshot was captured. A
// restore runs only on a host whose fingerprint matches the checkpoint host's. A value the host
// lacks is "none", such as the GPU and driver on a CPU-only host.
type Fingerprint struct {
	GPU    string `json:"gpu"`
	Driver string `json:"driver"`
	Kernel string `json:"kernel"`
}

func (f Fingerprint) fields() [][2]string {
	return [][2]string{
		{"gpu", f.GPU},
		{"driver", f.Driver},
		{"kernel", f.Kernel},
	}
}

// Complete refuses a fingerprint with an empty value, which means the collector skipped it.
func (f Fingerprint) Complete() error {
	var missing []string
	for _, field := range f.fields() {
		if field[1] == "" {
			missing = append(missing, field[0])
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("the fingerprint has no %s", strings.Join(missing, ", "))
	}
	return nil
}

// Differences lists each value that differs between the recorded fingerprint and this host's, such as
// `driver: checkpoint host 550.54.15, this host 535.183.01`. An empty list means they match.
func Differences(recorded, here Fingerprint) []string {
	var diffs []string
	theirs, ours := recorded.fields(), here.fields()
	for i := range theirs {
		if theirs[i][1] != ours[i][1] {
			diffs = append(diffs, fmt.Sprintf("%s: checkpoint host %s, this host %s", theirs[i][0], theirs[i][1], ours[i][1]))
		}
	}
	return diffs
}

// File is one file of the process snapshot. Path is relative to the restore point folder.
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	Sha256 string `json:"sha256"`
}

// Describe measures the size and checksum of each file. Paths are relative to root, the restore point folder.
func Describe(root string, paths []string) ([]File, error) {
	files := make([]File, 0, len(paths))
	for _, path := range paths {
		size, sum, err := measure(filepath.Join(root, path))
		if err != nil {
			return nil, err
		}
		files = append(files, File{Path: path, Size: size, Sha256: sum})
	}
	return files, nil
}

// Write writes the manifest under a temporary name and then renames it, so root never holds a
// half-written manifest. A folder with a manifest is a complete restore point.
func Write(root string, m Manifest) error {
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	temporary := filepath.Join(root, FileName+".tmp")
	if err := os.WriteFile(temporary, append(data, '\n'), 0o644); err != nil {
		return err
	}
	return os.Rename(temporary, filepath.Join(root, FileName))
}

// Load reads the manifest in root. It refuses a folder without one, a manifest from another schema
// version, or a manifest with an invalid checkpoint sequence.
func Load(root string) (Manifest, error) {
	data, err := os.ReadFile(filepath.Join(root, FileName))
	if errors.Is(err, os.ErrNotExist) {
		return Manifest{}, fmt.Errorf("%s has no %s, so it is not a complete restore point", root, FileName)
	}
	if err != nil {
		return Manifest{}, err
	}
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return Manifest{}, fmt.Errorf("read %s: %w", filepath.Join(root, FileName), err)
	}
	if m.SchemaVersion != SchemaVersion {
		return Manifest{}, fmt.Errorf("%s has schema_version %d, and this hib reads only %d", FileName, m.SchemaVersion, SchemaVersion)
	}
	if m.Sequence < 1 {
		return Manifest{}, fmt.Errorf("%s has sequence %d, want 1 or greater", FileName, m.Sequence)
	}
	return m, nil
}

// Verify checks that the manifest lists at least one file and that each file is inside root and has
// the size and checksum the manifest records.
func (m Manifest) Verify(root string) error {
	if len(m.Files) == 0 {
		return errors.New("the manifest lists no process snapshot files")
	}
	for _, f := range m.Files {
		if !filepath.IsLocal(f.Path) {
			return fmt.Errorf("%s points outside the restore point", f.Path)
		}
		size, sum, err := measure(filepath.Join(root, f.Path))
		if err != nil {
			return err
		}
		if size != f.Size {
			return fmt.Errorf("%s has %d bytes, want %d", f.Path, size, f.Size)
		}
		if sum != f.Sha256 {
			return fmt.Errorf("%s has checksum %s, want %s", f.Path, sum, f.Sha256)
		}
	}
	return nil
}

func measure(path string) (int64, string, error) {
	file, err := os.Open(path)
	if err != nil {
		return 0, "", err
	}
	defer file.Close()
	hash := sha256.New()
	size, err := io.Copy(hash, file)
	if err != nil {
		return 0, "", err
	}
	return size, hex.EncodeToString(hash.Sum(nil)), nil
}

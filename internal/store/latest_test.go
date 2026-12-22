package store

import (
	"errors"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/aws/smithy-go"

	"github.com/krishmula/hibernus/internal/layout"
)

func rootsUnder(base string) func(rp layout.RestorePoint) string {
	return func(rp layout.RestorePoint) string {
		return layout.LocalDir(base, rp.Workload, rp.Sequence, rp.Attempt)
	}
}

func putAll(t *testing.T, mem *Memory, keys ...string) {
	t.Helper()
	src := writeFile(t, t.TempDir(), "src", "x")
	for _, key := range keys {
		if err := mem.Put(bg, key, src, obj("x")); err != nil {
			t.Fatal(err)
		}
	}
}

func TestListListsRestorePointFoldersNewestFirst(t *testing.T) {
	mem := NewMemory()
	putAll(t, mem,
		"demo/ckpt-9-20261119T000000Z-0000abcd/manifest.json",
		"demo/ckpt-10-20261119T000000Z-0000abcd/manifest.json",
		"demo/ckpt-100-20261119T000000Z-0000abcd/manifest.json",
		"demo/ckpt-100-20261119T090000Z-0000abcd/manifest.json",  // a later attempt at sequence 100
		"demo/notes/readme.txt",                                  // not a restore point folder
		"demo/ckpt-007-20261119T000000Z-0000abcd/manifest.json",  // not the spelling that is written
		"demo/ckpt-5/manifest.json",                              // no attempt
		"demo/step-50-20261119T000000Z-0000abcd/manifest.json",   // old step prefix
		"demo2/ckpt-500-20261119T000000Z-0000abcd/manifest.json", // another workload
	)

	got, err := List(bg, mem, "demo")
	if err != nil {
		t.Fatal(err)
	}

	var keys []string
	for _, rp := range got {
		keys = append(keys, rp.Key())
	}
	want := []string{
		"demo/ckpt-100-20261119T090000Z-0000abcd",
		"demo/ckpt-100-20261119T000000Z-0000abcd",
		"demo/ckpt-10-20261119T000000Z-0000abcd",
		"demo/ckpt-9-20261119T000000Z-0000abcd",
	}
	if !slices.Equal(keys, want) {
		t.Fatalf("List = %v, want %v: numeric order, the latest attempt first, and only real restore point folders", keys, want)
	}
}

func TestNewestCompleteFindsTheNewestFolderWithAManifest(t *testing.T) {
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	putAll(t, mem, "demo/ckpt-8-20261119T000000Z-0000abcd/process/pages-1.img") // cut off before the manifest

	got, found, err := NewestComplete(bg, mem, "demo")

	if err != nil || !found || got != at("demo", 3) {
		t.Fatalf("NewestComplete = %+v, %v, %v; want sequence 3", got, found, err)
	}
	if _, found, err := NewestComplete(bg, mem, "demo2"); err != nil || found {
		t.Fatalf("NewestComplete for a workload with nothing stored = %v, %v; want not found", found, err)
	}
}

func TestFetchLatestPicksTheNewestRestorePoint(t *testing.T) {
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	publish(t, mem, "demo", 5)
	base := t.TempDir()

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(base))
	if err != nil {
		t.Fatal(err)
	}

	wantRoot := layout.LocalDir(base, "demo", 5, testAttempt)
	if got.Point != at("demo", 5) || got.Manifest.Sequence != 5 || got.Root != wantRoot {
		t.Fatalf("FetchLatest = %+v, manifest sequence %d, root %q; want sequence 5 in %q", got.Point, got.Manifest.Sequence, got.Root, wantRoot)
	}
	if len(got.Skipped) != 0 {
		t.Fatalf("skipped %v, want nothing", got.Skipped)
	}
}

func TestFetchLatestSkipsANewestFolderThatHasNoManifest(t *testing.T) {
	// An upload that was cut off: files, but no manifest.
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	putAll(t, mem, "demo/ckpt-8-20261119T000000Z-0000abcd/process/pages-1.img")

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}

	if got.Point.Sequence != 3 {
		t.Fatalf("restored sequence %d, want 3: sequence 8 has no manifest", got.Point.Sequence)
	}
	if len(got.Skipped) != 1 || got.Skipped[0].Point.Sequence != 8 || !errors.Is(got.Skipped[0].Reason, ErrBadRestorePoint) {
		t.Fatalf("skipped = %+v, want sequence 8 as a bad restore point", got.Skipped)
	}
}

func TestFetchLatestSkipsACorruptNewestRestorePoint(t *testing.T) {
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	publish(t, mem, "demo", 5)
	data, _ := mem.Data("demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img")
	data[0] ^= 0xff
	mem.Set("demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img", data)

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}

	if got.Point.Sequence != 3 || len(got.Skipped) != 1 || got.Skipped[0].Point.Sequence != 5 {
		t.Fatalf("FetchLatest = sequence %d, skipped %+v; want sequence 3 after skipping the corrupt sequence 5", got.Point.Sequence, got.Skipped)
	}
}

func TestFetchLatestSkipsARestorePointWhoseListedFileIsMissing(t *testing.T) {
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	publish(t, mem, "demo", 5)
	mem.Delete("demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img")

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}

	if got.Point.Sequence != 3 || !errors.Is(got.Skipped[0].Reason, ErrBadRestorePoint) {
		t.Fatalf("FetchLatest = sequence %d, skipped %+v; want sequence 3, with sequence 5 a bad restore point", got.Point.Sequence, got.Skipped)
	}
}

func TestFetchLatestWithNothingToRestore(t *testing.T) {
	_, err := FetchLatest(bg, NewMemory(), "demo", rootsUnder(t.TempDir()))

	if !errors.Is(err, ErrNoRestorePoint) {
		t.Fatalf("error = %v, want ErrNoRestorePoint", err)
	}
}

func TestFetchLatestWhenEveryRestorePointIsBad(t *testing.T) {
	mem := NewMemory()
	putAll(t, mem, "demo/ckpt-8-20261119T000000Z-0000abcd/process/pages-1.img")

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))

	if !errors.Is(err, ErrNoRestorePoint) || len(got.Skipped) != 1 {
		t.Fatalf("error = %v, skipped %+v; want ErrNoRestorePoint after skipping sequence 8", err, got.Skipped)
	}
}

func TestFetchLatestStopsOnAnErrorThatIsNotAboutTheRestorePoint(t *testing.T) {
	// A permission error says nothing about sequence 5. Trying sequence 3 would hide the real problem.
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	publish(t, mem, "demo", 5)
	var calls atomic.Int32
	mem.GetHook = func(key string) error {
		calls.Add(1)
		return &smithy.GenericAPIError{Code: "AccessDenied", Message: "not allowed"}
	}

	_, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))

	if err == nil || errors.Is(err, ErrNoRestorePoint) || !Permanent(err) {
		t.Fatalf("error = %v, want the AccessDenied error itself", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("Get was called %d times, want 1: it must not go on to an older restore point", calls.Load())
	}
}

func TestFetchLatestIgnoresOtherWorkloads(t *testing.T) {
	mem := NewMemory()
	publish(t, mem, "demo", 3)
	publish(t, mem, "demo2", 99)

	got, err := FetchLatest(bg, mem, "demo", rootsUnder(t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}

	if got.Point.Sequence != 3 {
		t.Fatalf("restored sequence %d, want 3: demo2 is another workload", got.Point.Sequence)
	}
}

func TestFetchErrorsAboutTheRestorePointSaySo(t *testing.T) {
	// A problem with the restore point itself is ErrBadRestorePoint. A problem reaching the store is not.
	missingManifest := NewMemory()
	putAll(t, missingManifest, "demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img")

	corrupt := NewMemory()
	publish(t, corrupt, "demo", 5)
	data, _ := corrupt.Data("demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img")
	data[0] ^= 0xff
	corrupt.Set("demo/ckpt-5-20261119T000000Z-0000abcd/process/pages-1.img", data)

	wrongSeq := NewMemory()
	publish(t, wrongSeq, "demo", 5)
	manifestBytes, _ := wrongSeq.Data("demo/ckpt-5-20261119T000000Z-0000abcd/manifest.json")
	wrongSeq.Set("demo/ckpt-6-20261119T000000Z-0000abcd/manifest.json", manifestBytes)

	for name, c := range map[string]struct {
		mem *Memory
		seq int
	}{
		"no manifest":                 {missingManifest, 5},
		"a corrupt file":              {corrupt, 5},
		"another sequence's manifest": {wrongSeq, 6},
	} {
		if _, err := Fetch(bg, c.mem, at("demo", c.seq), t.TempDir()); !errors.Is(err, ErrBadRestorePoint) {
			t.Errorf("%s: error = %v, want ErrBadRestorePoint", name, err)
		}
	}

	unreachable := NewMemory()
	publish(t, unreachable, "demo", 5)
	unreachable.GetHook = func(key string) error { return errors.New("connection reset") }
	if _, err := Fetch(bg, unreachable, at("demo", 5), t.TempDir()); err == nil || errors.Is(err, ErrBadRestorePoint) {
		t.Errorf("a network error: error = %v, want a failure that is not ErrBadRestorePoint", err)
	}
}

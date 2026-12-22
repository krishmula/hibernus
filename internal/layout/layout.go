// Package layout says where a restore point lives, so every other package asks here and never
// builds the path itself. Both locally and in S3, the folder is <workload>/ckpt-<seq>-<attempt>:
// stored files never change, so each checkpoint attempt needs its own folder that an earlier
// attempt at the same sequence, even one cut off halfway, cannot hold.
package layout

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const seqPrefix = "ckpt-"

// attemptTime is the first part of an attempt. It sorts as text in time order.
const attemptTime = "20060102T150405Z"

var (
	workloadName = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	attemptName  = regexp.MustCompile(`^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}$`)
	// bucketName is S3's rule in short: 3 to 63 lowercase letters, digits, dots, and hyphens.
	bucketName = regexp.MustCompile(`^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$`)
)

// RestorePoint names one restore point: one checkpoint attempt of a workload at a sequence number.
type RestorePoint struct {
	Bucket   string
	Workload string
	Sequence int
	Attempt  string // from NewAttempt
}

// NewAttempt names a checkpoint attempt that starts at now: the UTC time, then random hex, such
// as 20261119T163000Z-3fa94c1e. Attempts sort as text in time order.
func NewAttempt(now time.Time) string {
	random := make([]byte, 4)
	rand.Read(random) // never returns an error
	return now.UTC().Format(attemptTime) + "-" + hex.EncodeToString(random)
}

// ValidWorkload reports whether name can be a workload name and a folder name. A dot or two dots
// would match the character rule but point at the folder itself or its parent, so they are refused.
func ValidWorkload(name string) bool {
	return name != "." && name != ".." && workloadName.MatchString(name)
}

// ValidBucket reports whether name is a valid S3 bucket name, in the short form of S3's rule.
func ValidBucket(name string) bool { return bucketName.MatchString(name) }

func seqDir(sequence int) string { return seqPrefix + strconv.Itoa(sequence) } // never padded

// Folder returns the restore point's folder name under its workload, such as
// ckpt-1-20261119T163000Z-3fa94c1e.
func Folder(sequence int, attempt string) string {
	return seqDir(sequence) + "-" + attempt
}

// Key is the restore point's folder relative to the bucket, with forward slashes, such as
// demo/ckpt-1-20261119T163000Z-3fa94c1e.
func (rp RestorePoint) Key() string {
	return rp.Workload + "/" + Folder(rp.Sequence, rp.Attempt)
}

// LocalDir is the restore point's folder under a local store.
func LocalDir(store, workload string, sequence int, attempt string) string {
	return filepath.Join(store, workload, Folder(sequence, attempt))
}

// S3URL is the restore point's location in S3. It ends with a slash, because it is a folder.
func (rp RestorePoint) S3URL() string {
	return "s3://" + rp.Bucket + "/" + rp.Key() + "/"
}

// ParseS3URL reads a location such as s3://my-bucket/demo/ckpt-1-20261119T163000Z-3fa94c1e/.
// It accepts only the folder of one restore point, in the one spelling that S3URL writes, so two
// names never mean one folder.
func ParseS3URL(url string) (RestorePoint, error) {
	rest, ok := strings.CutPrefix(url, "s3://")
	if !ok {
		return RestorePoint{}, fmt.Errorf("%q is not an s3:// location", url)
	}
	parts := strings.Split(strings.TrimSuffix(rest, "/"), "/")
	if len(parts) != 3 {
		return RestorePoint{}, fmt.Errorf("%q should look like s3://<bucket>/<workload>/ckpt-<N>-<attempt>/, or s3://<bucket>/<workload>/ for the newest", url)
	}
	bucket, workload, dir := parts[0], parts[1], parts[2]
	if !bucketName.MatchString(bucket) {
		return RestorePoint{}, fmt.Errorf("%q: %q is not a valid bucket name", url, bucket)
	}
	if !ValidWorkload(workload) {
		return RestorePoint{}, fmt.Errorf("%q: %q is not a valid workload name", url, workload)
	}
	seq, attempt, ok := ParseFolder(dir)
	if !ok {
		return RestorePoint{}, fmt.Errorf("%q: %q is not a restore point folder such as ckpt-1-20261119T163000Z-3fa94c1e", url, dir)
	}
	return RestorePoint{Bucket: bucket, Workload: workload, Sequence: seq, Attempt: attempt}, nil
}

// ParseFolder reads a restore point folder name such as ckpt-1-20261119T163000Z-3fa94c1e. It
// accepts only the spelling that Key writes, so two names never mean one folder.
func ParseFolder(name string) (sequence int, attempt string, ok bool) {
	rest, ok := strings.CutPrefix(name, seqPrefix)
	digits, attempt, ok2 := strings.Cut(rest, "-")
	sequence, err := strconv.Atoi(digits)
	if !ok || !ok2 || err != nil || sequence < 1 || strconv.Itoa(sequence) != digits || !attemptName.MatchString(attempt) {
		return 0, "", false
	}
	return sequence, attempt, true
}

// ParseS3Workload reads s3://<bucket>/<workload>/, which names every restore point of a workload.
// hib restore takes it to mean the newest one.
func ParseS3Workload(url string) (bucket, workload string, err error) {
	rest, ok := strings.CutPrefix(url, "s3://")
	if !ok {
		return "", "", fmt.Errorf("%q is not an s3:// location", url)
	}
	parts := strings.Split(strings.TrimSuffix(rest, "/"), "/")
	if len(parts) != 2 {
		return "", "", fmt.Errorf("%q should look like s3://<bucket>/<workload>/", url)
	}
	if !bucketName.MatchString(parts[0]) {
		return "", "", fmt.Errorf("%q: %q is not a valid bucket name", url, parts[0])
	}
	if !ValidWorkload(parts[1]) {
		return "", "", fmt.Errorf("%q: %q is not a valid workload name", url, parts[1])
	}
	return parts[0], parts[1], nil
}

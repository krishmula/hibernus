package main

import (
	"reflect"
	"testing"
)

// Lines from the training process's mountinfo on a g5.xlarge with the Deep Learning AMI, plus one
// mount point with a space.
const g5Mountinfo = `187 186 259:2 / / rw,relatime - ext4 /dev/root rw,discard,errors=remount-ro
188 187 0:5 / /dev rw,nosuid,noexec,relatime - devtmpfs devtmpfs rw,size=8072560k,mode=755
189 188 0:25 / /dev/shm rw,nosuid,nodev - tmpfs tmpfs rw,inode64
190 188 0:26 / /dev/pts rw,nosuid,noexec,relatime - devpts devpts rw,gid=5,mode=620,ptmxmode=000
192 188 0:36 / /dev/hugepages rw,relatime - hugetlbfs hugetlbfs rw,pagesize=2M
193 187 0:99 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw
198 187 0:24 / /sys rw,nosuid,nodev,noexec,relatime - sysfs sysfs rw
199 198 0:29 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw
203 198 0:7 / /sys/kernel/debug rw,nosuid,nodev,noexec,relatime - debugfs debugfs rw
206 187 0:27 / /run rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw,size=3236352k,mode=755
210 206 0:53 / /run/user/1000 rw,nosuid,nodev,relatime - tmpfs tmpfs rw,size=1618172k,mode=700
216 187 7:0 / /snap/core20/2769 ro,nodev,relatime - squashfs /dev/loop0 ro
221 187 259:3 / /boot/efi rw,relatime - vfat /dev/nvme0n1p15 rw
222 187 252:0 / /opt/dlami/nvme rw,relatime - ext4 /dev/mapper/vg.01-lv_ephemeral rw
230 187 0:60 / /mnt/my\040data rw,relatime - tmpfs tmpfs rw
`

func TestMountsToDropKeepsOnlyTheListDeepestFirst(t *testing.T) {
	got := mountsToDrop(g5Mountinfo)
	want := []string{"/sys/kernel/debug", "/run/user/1000", "/snap/core20/2769", "/opt/dlami/nvme",
		"/dev/hugepages", "/boot/efi", "/mnt/my data"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("mountsToDrop =\n %q\nwant\n %q", got, want)
	}
}

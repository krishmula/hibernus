#!/usr/bin/env bash
# The two-host hookless test, run from a laptop that can SSH to both hosts. For each trial it
# starts the unmodified trainer on host A, dumps it at a random moment, streams the images through
# this laptop to host B, restores it there, and compares every loss with an uninterrupted run.
# Usage: two-host.sh <user@host A> <user@host B> [trials]
set -uo pipefail
a=$1 b=$2 trials=${3:-6}
on() { local host=$1; shift; ssh "$host" "cd hibernus && sudo scripts/hookless-test/host.sh $*"; }
now() { date +%s.%N; }

echo "A: $(on "$a" fingerprint)"
echo "B: $(on "$b" fingerprint)"
# A fresh private directory at the same path on both hosts, since the images are copied by absolute
# path. mkdir without -p fails if anything is already there, so no other user can plant a symlink.
work=$(ssh "$a" "sudo mktemp -d /var/tmp/hookless2.XXXXXX") && ssh "$b" "sudo mkdir -m 700 $work" \
	|| { echo "cannot create the work directory on both hosts"; exit 2; }
echo "work directory: $work"

for sync in 1 10; do
	on "$a" reference "$work/ref-$sync" "$sync"; on "$b" reference "$work/ref-$sync" "$sync"
	for host in "$a" "$b"; do
		if ! on "$host" losses "$work/ref-$sync" | grep -qx 'done'; then
			echo "uninterrupted run on $host did not finish for sync-every $sync; stopping"; exit 2
		fi
	done
	if ! cmp -s <(on "$a" losses "$work/ref-$sync") <(on "$b" losses "$work/ref-$sync"); then
		echo "uninterrupted runs on A and B differ for sync-every $sync; stopping"; exit 2
	fi
done
echo "reference: uninterrupted runs on A and B print identical losses in both modes"

fail=0
for t in $(seq 1 "$trials"); do
	sync=$(( t % 2 ? 1 : 10 )); dir=$work/t$t
	pid=$(on "$a" start "$dir" "$sync")
	deadline=$((SECONDS + 600)) started=1
	until [ "$(on "$a" steps "$dir")" -ge 5 ]; do
		if ! on "$a" alive "$pid" || [ $SECONDS -ge $deadline ]; then started=0; break; fi
		sleep 0.5
	done
	if [ $started = 0 ]; then
		echo "trial $t: the trainer exited or hung before step 5"; fail=1; ssh "$a" "sudo kill -9 $pid" 2>/dev/null; continue
	fi
	delay=$(awk -v s=$RANDOM 'BEGIN{srand(s); printf "%.2f", 1+rand()*20}'); sleep "$delay"
	at=$(on "$a" steps "$dir")
	t0=$(now)
	if ! on "$a" dump "$dir" "$pid"; then echo "trial $t: dump FAILED"; fail=1; continue; fi
	t1=$(now)
	ssh "$a" "sudo tar -C / -cf - ${dir#/} | zstd -1 -T0 -q" | ssh "$b" "zstd -d -q | sudo tar -C / -xf -"
	t2=$(now)
	if ! newpid=$(on "$b" restore "$dir"); then echo "trial $t: restore FAILED"; fail=1; continue; fi
	t3=$(now)
	on "$b" wait "$newpid"
	size=$(ssh "$a" "sudo du -sh $dir/img | cut -f1")
	if cmp -s <(on "$b" losses "$dir") <(on "$b" losses "$work/ref-$sync"); then verdict="losses match all 300 steps"
	else verdict="MISMATCH or incomplete"; fail=1; fi
	printf 'trial %d: sync-every %d, %d steps logged at dump, host PID %s on A then %s on B, dump %.1fs, copy %.1fs, restore %.1fs, images %s, %s\n' \
		"$t" "$sync" "$at" "$pid" "$newpid" "$(echo "$t1-$t0" | bc)" "$(echo "$t2-$t1" | bc)" "$(echo "$t3-$t2" | bc)" "$size" "$verdict"
	ssh "$a" "sudo rm -rf $dir/img"; ssh "$b" "sudo rm -rf $dir/img"
done
echo "== result: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail

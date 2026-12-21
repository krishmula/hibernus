#!/usr/bin/env bash
# The hookless test. Run as root on a GPU host with CRIU 4.x and cuda-checkpoint (see
# scripts/install-host.sh). For each trial it starts trainer.py with no Hibernus, waits a random
# time, runs criu dump on it mid-training, restores it, and compares its losses with a reference
# run. Usage: run.sh <python> [trials per mode]
set -uo pipefail
python=${1:?usage: run.sh <python> [trials]}
trials=${2:-8}
here=$(cd "$(dirname "$0")" && pwd)
# A fresh private directory, so no other user can plant files or symlinks where root writes logs.
work=$(mktemp -d /var/tmp/hookless.XXXXXX) || { echo "cannot create a work directory"; exit 2; }
steps=300

start() { # <log> <sync-every>: starts the trainer detached from this terminal, prints its PID
	setsid "$python" "$here/trainer.py" --steps $steps --sync-every "$2" </dev/null >"$1" 2>&1 &
	echo $!
}
wait_gone() { while kill -0 "$1" 2>/dev/null; do sleep 0.5; done; }
losses() { grep '^step ' "$1"; }
wait_step5() { # <pid> <log>: fails if the trainer exits, or 600 s pass, before it logs step 5
	local deadline=$((SECONDS + 600))
	until grep -q '^step 5 ' "$2" 2>/dev/null; do
		kill -0 "$1" 2>/dev/null && [ $SECONDS -lt $deadline ] || return 1
		sleep 0.2
	done
}

echo "work directory: $work"
echo "host: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader), $(criu --version | head -1), kernel $(uname -r)"
fail=0
for sync in 1 10; do
	echo "== mode sync-every=$sync"
	for ref in a b; do
		log=$work/ref-$sync-$ref.log
		pid=$(start "$log" $sync); wait_gone "$pid"
		if ! grep -q '^done' "$log"; then
			echo "reference run $ref did not finish; stopping. Its last lines:"; tail -5 "$log"; exit 2
		fi
	done
	if ! cmp -s <(losses "$work/ref-$sync-a.log") <(losses "$work/ref-$sync-b.log"); then
		echo "reference runs differ, so training isn't deterministic; stopping"; exit 2
	fi
	echo "reference: two uninterrupted runs match, $(losses "$work/ref-$sync-a.log" | wc -l) steps"
	for t in $(seq 1 "$trials"); do
		dir="$work/t-$sync-$t"; mkdir -p "$dir/img"
		pid=$(start "$dir/train.log" $sync)
		if ! wait_step5 "$pid" "$dir/train.log"; then
			echo "trial $t: the trainer exited or hung before step 5: $(tail -3 "$dir/train.log")"; fail=1; kill -9 "$pid" 2>/dev/null; continue
		fi
		delay=$(awk -v s=$RANDOM 'BEGIN{srand(s); printf "%.2f", 1+rand()*20}')
		sleep "$delay"
		before=$(grep -c '^step ' "$dir/train.log")
		t0=$(date +%s.%N)
		if ! criu dump -t "$pid" -D "$dir/img" -o dump.log -v4 >/dev/null 2>&1; then
			echo "trial $t: delay ${delay}s, criu dump FAILED: $(grep -m3 Error "$dir/img/dump.log")"; fail=1; kill -9 "$pid" 2>/dev/null; continue
		fi
		t1=$(date +%s.%N)
		wait_gone "$pid"
		if ! criu restore -D "$dir/img" -o restore.log -v4 --restore-detached >/dev/null 2>&1; then
			echo "trial $t: delay ${delay}s, criu restore FAILED: $(grep -m3 Error "$dir/img/restore.log")"; fail=1; continue
		fi
		t2=$(date +%s.%N)
		wait_gone "$pid"
		size=$(du -sh "$dir/img" | cut -f1)
		if cmp -s <(losses "$dir/train.log") <(losses "$work/ref-$sync-a.log") && grep -q '^done' "$dir/train.log"; then
			verdict="losses match all $steps steps"
		else
			verdict="MISMATCH or incomplete ($(losses "$dir/train.log" | wc -l) steps)"; fail=1
		fi
		printf 'trial %d: delay %ss, %d steps logged at dump, dump %.1fs, restore %.1fs, images %s, %s\n' \
			"$t" "$delay" "$before" "$(echo "$t1-$t0" | bc)" "$(echo "$t2-$t1" | bc)" "$size" "$verdict"
		rm -rf "$dir/img"/pages-*.img
	done
done
echo "== result: $([ $fail -eq 0 ] && echo PASS || echo FAIL)"
exit $fail

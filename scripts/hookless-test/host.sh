#!/usr/bin/env bash
# The host side of two-host.sh. Run as root from the repository root on a host prepared by
# scripts/install-host.sh, with bin/hib built. It uses hib's own internal commands, so the trainer
# starts and restores the way hib run and hib restore do it, only without a training hook.
set -euo pipefail
hib=$PWD/bin/hib
python=${PYTHON:-/opt/pytorch/bin/python}
trainer=$PWD/scripts/hookless-test/trainer.py
case $1 in
start) # <dir> <sync-every>: start the trainer as PID 1 of new PID and mount namespaces; print its host PID
	mkdir -p "$2"
	# setsid inside the namespace, as hib run does: CRIU refuses a session leader outside it.
	unshare --pid --mount --fork setsid "$hib" _start-training-process "$python" "$python" "$trainer" \
		--steps 300 --sync-every "$3" </dev/null >"$2/train.log" 2>&1 &
	until pid=$(pgrep -P $! 2>/dev/null); do sleep 0.1; done
	echo "$pid"
	;;
reference) # <dir> <sync-every>: one uninterrupted run, the same way
	pid=$("$0" start "$2" "$3")
	while kill -0 "$pid" 2>/dev/null; do sleep 0.5; done
	;;
steps) # <dir>: how many steps the trainer has logged
	grep -c '^step ' "$2/train.log" || true
	;;
dump) # <dir> <pid>: CRIU dumps the trainer and ends it
	mkdir -p "$2/img"
	criu dump -t "$3" -D "$2/img" -o dump.log -v4 || { grep -m3 Error "$2/img/dump.log" >&2; exit 1; }
	;;
restore) # <dir>: CRIU restores the trainer on a bare copy of /, as hib restore does; print its host PID
	bare=$(mktemp -d /tmp/hib-root-XXXXXX)
	unshare --mount "$hib" _restore-in-root "$bare" criu restore --root "$bare" -D "$2/img" \
		--restore-detached --pidfile "$2/restored.pid" -o restore.log -v4 >/dev/null 2>&1 \
		|| { grep -m3 Error "$2/img/restore.log" >&2; exit 1; }
	rmdir "$bare"
	cat "$2/restored.pid"
	;;
alive) # <pid>: succeeds while the process runs
	kill -0 "$2" 2>/dev/null
	;;
wait) # <pid>
	while kill -0 "$2" 2>/dev/null; do sleep 0.5; done
	;;
losses) # <dir>
	grep '^step ' "$2/train.log"
	grep -q '^done' "$2/train.log" && echo 'done'
	;;
fingerprint)
	echo "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader), $(criu --version | head -1), kernel $(uname -r), packages $(dpkg-query -W -f='${Package} ${Version}\n' | md5sum | cut -c1-12)"
	;;
esac

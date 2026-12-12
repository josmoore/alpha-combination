#!/bin/bash
# Run from your Mac Terminal. One login, then each stage is one command:
#   ./fulton.sh login   - log in to Fulton once (password + Duo); stays open 8 hours
#   ./fulton.sh pilot   - upload code, run coefficients + pilot checks, wait, download results
#   ./fulton.sh full    - upload code, run grid -> select -> tilts -> report, wait, download results
#   ./fulton.sh status  - show running jobs and the latest log lines
#   ./fulton.sh wait pilot|full - resume waiting for already-submitted jobs, then download
#   ./fulton.sh fetch   - download results and logs again
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
host=josmoore@ssh.rc.byu.edu
remote=q-bot/signal-tilts-20261127
sock="$HOME/.ssh/cm-fulton-%r@%h:%p"
# Remote commands run in a login shell so Slurm (sbatch, squeue) is on PATH.
ssh_() { ssh -o ControlPath="$sock" "$host" "bash -lc $(printf '%q' "$*")"; }
rs() { rsync -a -e "ssh -o ControlPath=$sock" "$@"; }

require_login() {
  ssh -o ControlPath="$sock" -O check "$host" 2>/dev/null || { echo "Not logged in. Run: ./fulton.sh login"; exit 1; }
}
upload() {
  rs --exclude results --exclude logs --exclude __pycache__ --exclude '*.txt' "$here/" "$host:$remote/"
  ssh_ "chmod +x $remote/submit.sh"
}
fetch() {
  mkdir -p "$here/results" "$here/logs"
  rs "$host:$remote/results/" "$here/results/" || true
  rs "$host:$remote/logs/" "$here/logs/" || true
  echo "Downloaded results to $here/results"
}
status() {
  ssh_ "squeue -u josmoore -n signal-tilts -o '%.12i %.10T %.10M %.20R' ; ls -t $remote/logs/*.out 2>/dev/null | head -1 | xargs -r tail -n 3"
}
wait_jobs() {
  # Wait on the exact job IDs printed by submit.sh (saved in last_submit_<stage>.txt).
  ids=$(grep -oE '[0-9]{6,}' "$here/last_submit_$1.txt" | paste -sd, -)
  [ -n "$ids" ] || { echo "No job IDs found in last_submit_$1.txt"; exit 1; }
  # sacct reports every listed job even after some finish (squeue -j errors on finished IDs).
  while ssh_ "sacct -n -X -j $ids -o State 2>/dev/null || true" | grep -qE 'PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|SUSPENDED|RESIZING'; do
    echo "---- $(date +%H:%M) jobs still running ($ids)"; status || true; sleep 60
  done
  echo "Jobs $ids finished:"
  ssh_ "sacct -n -X -j $ids -o JobID,JobName%14,State,Elapsed 2>/dev/null || true"
}

case "${1:-}" in
  login)  mkdir -p "$HOME/.ssh"; ssh -M -o ControlPath="$sock" -o ControlPersist=8h -fN "$host" && echo "Connected to Fulton." ;;
  pilot|full) require_login; upload; ssh_ "cd $remote && ./submit.sh $1" | tee "$here/last_submit_$1.txt"; wait_jobs "$1"; fetch
              echo "DONE: tell Claude the $1 stage finished." ;;
  rerun)  require_login; upload; ssh_ "cd $remote && ./submit.sh tilts $2" | tee "$here/last_submit_rerun.txt"; wait_jobs rerun; fetch
          echo "DONE: tell Claude the rerun finished." ;;
  wait)   require_login; wait_jobs "${2:-full}"; fetch; echo "DONE: tell Claude the ${2:-full} stage finished." ;;
  status) require_login; status ;;
  fetch)  require_login; fetch ;;
  *) sed -n 2,8p "$0" ;;
esac

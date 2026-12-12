#!/bin/bash
# Run from your Mac Terminal. One login, then each stage is one command:
#   ./fulton.sh login   - log in to Fulton once (password + Duo); stays open 8 hours
#   ./fulton.sh pilot   - upload code, load alphas + audit data endpoint + pilot checks, wait, download
#   ./fulton.sh full    - upload code, run 16 strategies -> checks -> report, wait, download results
#   ./fulton.sh status  - show running jobs and the latest log lines
#   ./fulton.sh wait pilot|full - resume waiting for already-submitted jobs, then download
#   ./fulton.sh cancel full - cancel the jobs from the last full submission (only those IDs)
#   ./fulton.sh compare - after both runs finish: side-by-side comparison charts and table
#   ./fulton.sh codex  - show Codex's quick adaptive-TC run status and copy its results
#   ./fulton.sh fetch   - download results and logs again
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
host=josmoore@ssh.rc.byu.edu
remote=q-bot/adaptive-combination-20261130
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
  rs --exclude "holdings_*.parquet" "$host:$remote/results/" "$here/results/" || true
  rs "$host:$remote/logs/" "$here/logs/" || true
  echo "Downloaded results to $here/results"
}
status() {
  ssh_ "squeue -u josmoore -n adaptive-comb -o '%.12i %.10T %.10M %.20R' ; ls -t $remote/logs/*.out 2>/dev/null | head -1 | xargs -r tail -n 3"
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
  report) require_login; upload; ssh_ "cd $remote && ./submit.sh report" | tee "$here/last_submit_report.txt"; wait_jobs report; fetch
          echo "DONE: tell Claude the report finished." ;;
  cancel) require_login; ids=$(grep -oE '[0-9]{6,}' "$here/last_submit_${2:-full}.txt" | tr '\n' ' ')
          ssh_ "scancel $ids"; echo "Cancelled jobs: $ids" ;;
  oos)    require_login; upload; ssh_ "cd $remote && ./submit.sh oos" | tee "$here/last_submit_oos.txt"; wait_jobs oos; fetch
          echo "DONE: out-of-sample chart in results/figures/out_of_sample_cumulative.png" ;;
  compare) require_login; upload; ssh_ "cd $remote && ./submit.sh compare" | tee "$here/last_submit_compare.txt"; wait_jobs compare; fetch
          echo "DONE: tell Claude the comparison finished." ;;
  kappa)  # Start the kappa>0 test continuation in Codex's folder (uploads only the two new files)
          require_login
          cdir=q-bot/adaptive-tc-25-quick-20261130
          src="$HOME/Documents/Codex/2026-11-18/lo/outputs/adaptive-tc-25-quick-20261130"
          rs "$src/test_kappa.py" "$src/test_kappa.sbatch" "$host:$cdir/"
          ssh_ "cd $cdir && ls results/train/state_1_2015.json && sbatch --parsable test_kappa.sbatch" | tee "$here/last_submit_kappa.txt"
          echo "Submitted. Check progress with ./fulton.sh codex" ;;
  codex)  # Status and results of Codex's quick adaptive-TC run (q-bot/adaptive-tc-25-quick-20261130)
          require_login
          cdir=q-bot/adaptive-tc-25-quick-20261130
          dest="$HOME/Documents/Codex/2026-11-18/lo/outputs/adaptive-tc-25-quick-20261130"
          ssh_ "squeue -u josmoore -o '%.14i %.14j %.10T %.10M %.20R'; echo; ls -t $cdir/logs/*.out 2>/dev/null | head -9 | while read f; do echo == \$f; tail -n 3 \$f; done; for f in \$(ls -t $cdir/logs/*.err 2>/dev/null | head -8); do if [ -s \$f ]; then echo == ERR \$f; tail -n 5 \$f; fi; done"
          mkdir -p "$dest/results" "$dest/logs"
          rs --exclude "holdings*" --exclude "*.npz" "$host:$cdir/results/" "$dest/results/" || true
          rs "$host:$cdir/logs/" "$dest/logs/" || true
          echo "DONE: Codex run status shown; results copied to $dest" ;;
  wait)   require_login; wait_jobs "${2:-full}"; fetch; echo "DONE: tell Claude the ${2:-full} stage finished." ;;
  status) require_login; status ;;
  export) require_login; upload; ssh_ "cd $remote && PYTHONPATH=/home/josmoore/libraries/sf-quant/src /home/josmoore/sf-quant-comb-alphas/.venv/bin/python export.py"; fetch; echo "DONE: tell Claude export finished." ;;
  fetch)  require_login; fetch ;;
  *) sed -n 2,8p "$0" ;;
esac

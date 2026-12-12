#!/bin/bash
# Run from your Mac Terminal in this folder:
#   ./fulton.sh login          - log in once (password + Duo); stays open 8 hours
#   ./fulton.sh probe          - check signal names and data coverage
#   ./fulton.sh submit STAGE   - upload code, submit STAGE, wait, download results
#   ./fulton.sh status | wait STAGE | cancel STAGE | fetch
# Another user: export FULTON_USER=<netid> (and SF_QUANT_SRC / SF_PYTHON if your paths differ) first.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
user="${FULTON_USER:-josmoore}"                    # your BYU Fulton (ORC) username
host="$user@ssh.rc.byu.edu"
remote="${FULTON_DIR:-q-bot/research-20261201}"   # folder under your Fulton home
rhome="/home/$user"
src="${SF_QUANT_SRC:-$rhome/libraries/sf-quant/src}"            # sf-quant checkout on Fulton
py="${SF_PYTHON:-$rhome/sf-quant-comb-alphas/.venv/bin/python}"  # Python with sf-quant dependencies
sock="$HOME/.ssh/cm-fulton-%r@%h:%p"
# Remote commands run in a login shell so Slurm (sbatch, squeue) is on PATH.
ssh_() { ssh -o ControlPath="$sock" "$host" "bash -lc $(printf '%q' "$*")"; }
rs() { rsync -a -e "ssh -o ControlPath=$sock" "$@"; }

require_login() {
  ssh -o ControlPath="$sock" -O check "$host" 2>/dev/null || { echo "Not logged in. Run: bash fulton.sh login"; exit 1; }
}
upload() {
  rs --exclude results --exclude logs --exclude __pycache__ --exclude '*.txt' "$here/" "$host:$remote/"
  ssh_ "chmod +x $remote/submit.sh 2>/dev/null || true"
}
fetch() {
  mkdir -p "$here/results" "$here/logs"
  rs --exclude "holdings_*.parquet" --exclude alphas --exclude "junk/junk_*.parquet" --exclude "obs/obs_*" --exclude "obs/ret_*" "$host:$remote/results/" "$here/results/" || true
  rs "$host:$remote/logs/" "$here/logs/" || true
  echo "Downloaded results to $here/results"
}
status() {
  ssh_ "squeue -u $user -n research -o '%.12i %.10T %.10M %.20R' ; ls -t $remote/logs/*.out 2>/dev/null | head -1 | xargs -r tail -n 3"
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
  probe)  require_login; upload; ssh_ "cd $remote && mkdir -p results && PYTHONPATH=$src $py probe.py 2>&1 | tee results/probe.txt"; fetch; echo "DONE: tell Claude the probe finished." ;;
  submit) require_login; upload; ssh_ "cd $remote && SF_QUANT_SRC=$src SF_PYTHON=$py ./submit.sh ${2:?stage}" | tee "$here/last_submit_$2.txt"; wait_jobs "$2"; fetch; echo "DONE: tell Claude the $2 stage finished." ;;
  check)  require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py pilot_check.py > results/pilot_check.txt 2>&1; tail -3 results/pilot_check.txt"; rs "$host:$remote/results/pilot_check.txt" "$here/results/"; echo "DONE: tell Claude the check finished." ;;
  charts) require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py charts.py 2>&1 | tail -5"; rs "$host:$remote/results/charts/" "$here/results/charts/"; echo "DONE: tell Claude the charts finished." ;;
  stats)  require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py extra_stats.py 2>&1 | tail -3"; rs "$host:$remote/results/report/train_test_stats_core3.csv" "$here/results/report/"; echo "DONE: tell Claude the stats finished." ;;
  slopes) require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py forecast_slopes.py 2>&1 | tail -3"; rs "$host:$remote/results/report/forecast_tests_ols.csv" "$here/results/report/"; echo "DONE: tell Claude the slopes finished." ;;
  fits)   require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py fits_export.py 2>&1 | tail -2"; rs "$host:$remote/results/report/fits_ols.csv" "$here/results/report/"; echo "DONE: tell Claude the fits finished." ;;
  combo)  require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py combo_export.py 2>&1 | tail -2"; rs "$host:$remote/results/report/combo_series_core3.csv" "$host:$remote/results/report/fits_all.csv" "$here/results/report/"; echo "DONE: tell Claude the combo export finished." ;;
  junkx)  require_login; upload; ssh_ "cd $remote && PYTHONPATH=$src $py junk_export.py 2>&1 | tail -3"; rs "$host:$remote/results/report/junk_series.csv" "$here/results/report/"; echo "DONE: tell Claude the junk export finished." ;;
  regjunkx) require_login; rs "$host:$remote/results/report/junkreg_fits.csv" "$host:$remote/results/report/junkreg_forecast.csv" "$host:$remote/results/junkreg_setup.json" "$here/results/report/"; echo "DONE: tell Claude the ridge-junk files are downloaded." ;;
  status) require_login; status ;;
  wait)   require_login; wait_jobs "${2:?stage}"; fetch; echo "DONE: tell Claude the $2 stage finished." ;;
  cancel) require_login; ids=$(grep -oE '[0-9]{6,}' "$here/last_submit_${2:?stage}.txt" | tr '\n' ' '); ssh_ "scancel $ids"; echo "cancelled $ids" ;;
  fetch)  require_login; fetch ;;
  *) echo "usage: ./fulton.sh login|probe|submit STAGE|status|wait STAGE|cancel STAGE|fetch"; exit 1 ;;
esac

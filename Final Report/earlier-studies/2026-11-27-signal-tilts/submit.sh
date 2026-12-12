#!/bin/bash
# ./submit.sh pilot   -> coefficients, then pilot checks
# ./submit.sh full    -> grid (2005-2014) -> select -> tilts (2005-last) -> report
set -euo pipefail
cd /home/josmoore/q-bot/signal-tilts-20261127
mkdir -p logs
prep="${TILT_PREP:-$HOME/q-bot/five-signal-split-20261118/black-litterman/prepared}"
last=$(ls "$prep"/panel_*.parquet | sed -E 's/.*panel_([0-9]{4})\.parquet/\1/' | sort -n | tail -1)
case "${1:-}" in
  pilot)
    c=$(sbatch --parsable run.sbatch coefs)
    p=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$c run.sbatch pilot)
    echo "coefs=$c pilot=$p" ;;
  full)
    g=$(sbatch --parsable --array=2005-2014 run.sbatch grid)
    s=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$g run.sbatch select)
    t=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$s --array=2005-$last run.sbatch tilts)
    r=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$t run.sbatch report)
    echo "grid=$g select=$s tilts=$t(2005-$last) report=$r" ;;
  tilts)
    # ./submit.sh tilts 2025-2026 -> rerun those tilt years, then the report
    t=$(sbatch --parsable --array="$2" run.sbatch tilts)
    r=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$t run.sbatch report)
    echo "tilts=$t($2) report=$r" ;;
  *) echo "usage: $0 pilot|full|tilts YEARS"; exit 1 ;;
esac

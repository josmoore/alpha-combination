#!/bin/bash
# ./submit.sh pilot  -> prep (alphas + data audit) then pilot
# ./submit.sh full   -> 16 strategies (array 0-15) -> checks -> report
set -euo pipefail
cd /home/josmoore/q-bot/adaptive-combination-20261130
mkdir -p logs
dep="--kill-on-invalid-dep=yes --dependency=afterok"
case "${1:-}" in
  pilot)
    p=$(sbatch --parsable run.sbatch prep)
    q=$(sbatch --parsable $dep:$p run.sbatch pilot)
    echo "prep=$p pilot=$q" ;;
  full)
    s=$(sbatch --parsable --array=0-15 run.sbatch strategy)
    c=$(sbatch --parsable $dep:$s run.sbatch checks)
    r=$(sbatch --parsable $dep:$c run.sbatch report)
    echo "strategies=$s checks=$c report=$r" ;;
  report)
    c=$(sbatch --parsable run.sbatch checks)
    r=$(sbatch --parsable $dep:$c run.sbatch report)
    echo "checks=$c report=$r" ;;
  oos)
    c=$(sbatch --parsable --cpus-per-task=1 --mem=4G --time=00:10:00 run.sbatch oos)
    echo "oos=$c" ;;
  compare)
    c=$(sbatch --parsable --cpus-per-task=1 --mem=8G --time=00:20:00 run.sbatch compare)
    echo "compare=$c" ;;
  *) echo "usage: $0 pilot|full|report"; exit 1 ;;
esac

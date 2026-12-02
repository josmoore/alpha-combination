#!/bin/bash
# ./submit.sh regress -> alphas -> obs -> regress (everything the regression report needs)
# ./submit.sh pilot -> alphas -> obs (one task per year) -> regress -> 8 short pilot backtests -> checks
# ./submit.sh full  -> 42 backtests -> checks -> report
# ./submit.sh report -> checks -> report
set -euo pipefail
cd /home/josmoore/q-bot/research-20261201
mkdir -p logs results
dep="--kill-on-invalid-dep=yes --dependency=afterok"
small="--cpus-per-task=2 --mem=24G --time=02:00:00"
case "${1:-}" in
  regress)  # data + regressions only: alphas -> obs (one task per year) -> fits and prediction diagnostics
    a=$(sbatch --parsable $small run.sbatch alphas)
    o=$(sbatch --parsable $small $dep:$a --array=0-25 run.sbatch obs)
    r=$(sbatch --parsable --cpus-per-task=4 --mem=96G --time=04:00:00 $dep:$o run.sbatch regress)
    echo "alphas=$a obs=$o regress=$r" ;;
  pilot)
    a=$(sbatch --parsable $small run.sbatch alphas)
    o=$(sbatch --parsable $small $dep:$a --array=0-25 run.sbatch obs)
    r=$(sbatch --parsable --cpus-per-task=4 --mem=96G --time=04:00:00 $dep:$o run.sbatch regress)
    p=$(sbatch --parsable $dep:$r --array=0,7,12,15,19,29,31,41 --time=02:00:00 run.sbatch pilot)
    echo "alphas=$a obs=$o regress=$r pilot=$p" ;;
  full)
    g=$(sbatch --parsable --cpus-per-task=4 --mem=96G --time=04:00:00 run.sbatch regress)
    s=$(sbatch --parsable $dep:$g --array=0-41 run.sbatch port)
    c=$(sbatch --parsable $small $dep:$s run.sbatch checks)
    r=$(sbatch --parsable $small $dep:$c run.sbatch report)
    echo "regress=$g strategies=$s checks=$c report=$r" ;;
  amrwm)   # rerun the 12 monthly AMRW strategies (tasks 30-41), then checks and report
    s=$(sbatch --parsable --array=30-41 --time=04:00:00 run.sbatch port)
    c=$(sbatch --parsable $small $dep:$s run.sbatch checks)
    r=$(sbatch --parsable $small $dep:$c run.sbatch report)
    echo "strategies=$s checks=$c report=$r" ;;
  freq)    # weekly + semimonthly Equal-Alpha and AMRW (tasks 42-51), then checks and report
    s=$(sbatch --parsable --array=42-51 run.sbatch port)
    c=$(sbatch --parsable $small $dep:$s run.sbatch checks)
    r=$(sbatch --parsable $small $dep:$c run.sbatch report)
    echo "strategies=$s checks=$c report=$r" ;;
  freqpilot)  # short pilots of weekly and semimonthly AMRW
    p=$(sbatch --parsable --array=44,49 --time=01:00:00 run.sbatch pilot)
    echo "pilot=$p" ;;
  report)
    c=$(sbatch --parsable $small run.sbatch checks)
    r=$(sbatch --parsable $small $dep:$c run.sbatch report)
    echo "checks=$c report=$r" ;;
  *) echo "usage: $0 pilot|full|report"; exit 1 ;;
esac

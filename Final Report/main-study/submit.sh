#!/bin/bash
# ./submit.sh pilot -> alphas -> obs (one task per year) -> regress -> 8 short pilot backtests -> checks
# ./submit.sh full  -> 42 backtests -> checks -> report
# ./submit.sh report -> checks -> report
set -euo pipefail
cd /home/josmoore/q-bot/research-20261201
mkdir -p logs results
dep="--kill-on-invalid-dep=yes --dependency=afterok"
small="--cpus-per-task=2 --mem=24G --time=02:00:00"
case "${1:-}" in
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
  junkpilot)  # build the junk signals, then short pilots of daily and monthly AMRW with junk (tasks 53, 55)
    j=$(sbatch --parsable $small --time=04:00:00 run.sbatch junk)
    p=$(sbatch --parsable $dep:$j --array=53,55 --time=02:00:00 run.sbatch pilot)
    echo "junk=$j pilot=$p" ;;
  junk)       # rebuild junk signals, then core 3 + junk: Equal-Alpha and AMRW eta 300, daily and monthly,
              # two junk speeds (tasks 52-59)
    j=$(sbatch --parsable $small --time=04:00:00 run.sbatch junk)
    s=$(sbatch --parsable $dep:$j --array=52-59 run.sbatch port)
    echo "junk=$j strategies=$s" ;;
  amrwneg)    # signed AMRW (negative weights allowed), eta 300: core 3 and core 3 + junk 0.5, daily and monthly
    s=$(sbatch --parsable --array=60-63 run.sbatch port)
    echo "strategies=$s" ;;
  regjunk)    # ridge/OLS on core 3 + junk 0.5 vs core 3: fits and forecast tests, 3 windows, daily + monthly
    r=$(sbatch --parsable --cpus-per-task=4 --mem=96G --time=06:00:00 run.sbatch regjunk)
    echo "regjunk=$r" ;;
  overnight)  # 7 Dec: ridge fits (4 sets) -> 20 backtests (tasks 64-83) -> CSV export (runs even if some fail)
    r=$(sbatch --parsable --cpus-per-task=4 --mem=128G --time=08:00:00 run.sbatch regjunk)
    s=$(sbatch --parsable $dep:$r --array=64-83 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$s run.sbatch export)
    echo "regjunk=$r strategies=$s export=$x" ;;
  dec7)       # 7 Dec evening: BAB alpha -> fixed hybrid, ridge-cap AMRW, BAB tilts (tasks 84-101) -> export
    b=$(sbatch --parsable $small --time=04:00:00 run.sbatch bab)
    s=$(sbatch --parsable $dep:$b --array=84-101 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$s run.sbatch export)
    echo "bab=$b strategies=$s export=$x" ;;
  allsig)     # 7 Dec late: build 5 signals -> 11 long-short screens (1% TE, 2000-2019) -> survivors ->
              # ridge fits on survivors -> 12 combination backtests (tasks 113-124) -> export
    g=$(sbatch --parsable --cpus-per-task=4 --mem=96G --time=08:00:00 --array=0-4 run.sbatch sigbuild)
    s=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterany:$g --array=102-112 --time=06:00:00 run.sbatch port)
    l=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$s run.sbatch select)
    r=$(sbatch --parsable --cpus-per-task=4 --mem=160G --time=10:00:00 $dep:$l run.sbatch regjunk allsig)
    c=$(sbatch --parsable $dep:$r --array=113-124 --time=24:00:00 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$c run.sbatch export)
    echo "sigbuild=$g screen=$s select=$l regjunk=$r combos=$c export=$x" ;;
  fixes)      # 9 Dec: 3 proposed fixes x 3 signal sets x daily/monthly (tasks 125-142) -> export
    s=$(sbatch --parsable --array=125-142 --time=24:00:00 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$s run.sbatch export)
    echo "strategies=$s export=$x" ;;
  te5)        # 9 Dec: 5% predicted TE; EA / AMRW / MVE / Anchor x core3, plus_mom, allsig x daily/monthly (tasks 143-166)
              # speed: more threads for the daily runs with many tilt solves per day (19 for allsig), small jobs elsewhere
    a=$(sbatch --parsable --array=160-162 --cpus-per-task=20 --mem=64G --time=12:00:00 run.sbatch port)
    b=$(sbatch --parsable --array=152-154 --cpus-per-task=10 --time=12:00:00 run.sbatch port)
    c=$(sbatch --parsable --array=144-146 --cpus-per-task=8 --time=12:00:00 run.sbatch port)
    d=$(sbatch --parsable --array=143,147-151,155-159,163-166 --cpus-per-task=4 --mem=32G --time=06:00:00 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$a:$b:$c:$d run.sbatch export_te5)
    echo "strategies=$a,$b,$c,$d export=$x" ;;
  avg)        # 9 Dec: monthly AMRW on the 3/6/12-month average marginal score, 4 sets (tasks 171-182) -> export
    s=$(sbatch --parsable --array=171-182 --cpus-per-task=4 --mem=32G --time=03:00:00 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$s run.sbatch export)
    echo "strategies=$s export=$x" ;;
  pm25)       # 9 Dec: MPMV (amrwmve) and Anchor on core 3 + momentum at 2.5% TE (tasks 167-170) -> export
    a=$(sbatch --parsable --array=169,170 --cpus-per-task=4 --mem=32G --time=04:00:00 run.sbatch port)
    b=$(sbatch --parsable --array=167,168 --cpus-per-task=10 --time=12:00:00 run.sbatch port)
    x=$(sbatch --parsable $small --kill-on-invalid-dep=yes --dependency=afterany:$a:$b run.sbatch export)
    echo "strategies=$a,$b export=$x" ;;
  report)
    c=$(sbatch --parsable $small run.sbatch checks)
    r=$(sbatch --parsable $small $dep:$c run.sbatch report)
    echo "checks=$c report=$r" ;;
  *) echo "usage: $0 pilot|full|report|junkpilot|junk|amrwneg|regjunk|overnight|dec7|allsig|fixes"; exit 1 ;;
esac

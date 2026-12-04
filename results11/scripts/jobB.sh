#!/usr/bin/env bash
cd /home/claude/calc/hcss_pilot10
R=/home/claude/calc/runs
for T in 0.120 0.125 0.110 0.130 0.115 0.100 0.140 0.150; do for K in dodeca hexlat; do
  o=$R/melt2300/T${T}_$K
  [ -f $o/run_info.json ] || python3 run_pilot2.py --init $K --lam 1.93 --P 0.735 --T $T --N 2100 --sweeps 400000 --analyze-every 40000 --snap-every 40000 --no-sk --out $o > $R/logs/melt_${T}_$K.log 2>&1
done; done
echo JOBB_DONE

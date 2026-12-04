#!/usr/bin/env bash
cd /home/claude/calc/hcss_pilot10
R=/home/claude/calc/runs
[ -f $R/coex/A_T0.06_long/run_info.json ] || python3 run_coex.py --left A --right hexlat --lam 1.93 --T 0.06 --P 0.735 --ny 24 --nR 16 --sweeps 400000 --analyze-every 2000 --snap-every 20000 --out $R/coex/A_T0.06_long > $R/logs/coex_long.log 2>&1
for P in 0.67 0.735 0.70 0.77 0.64; do for T in 0.06 0.08 0.04 0.10; do for K in A B dodeca; do
  o=$R/fe/${K}_P${P}_T${T}.json
  [ -f $o ] || python3 fl_free_energy.py --sites mean --kind $K --lam 1.93 --P $P --T $T --N 931 --out $o > $R/logs/fe_${K}_${P}_${T}.log 2>&1
done; done; done
echo JOBA_DONE

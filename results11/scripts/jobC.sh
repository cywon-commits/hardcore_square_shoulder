#!/usr/bin/env bash
cd /home/claude/calc/hcss_pilot10
R=/home/claude/calc/runs
run(){ o=$R/melt2300/T$1_$2; [ -f $o/run_info.json ] || python3 run_pilot2.py --init $2 --lam 1.93 --P 0.735 --T $1 --N 2100 --sweeps 400000 --analyze-every 40000 --snap-every 40000 --no-sk --out $o > $R/logs/melt_$1_$2.log 2>&1; }
( run 0.140 dodeca; run 0.150 dodeca; run 0.100 hexlat ) &
( run 0.140 hexlat; run 0.150 hexlat ) &
wait; echo JOBC_DONE

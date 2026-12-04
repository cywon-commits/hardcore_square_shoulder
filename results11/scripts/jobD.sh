#!/usr/bin/env bash
cd /home/claude/calc/hcss_pilot10
R=/home/claude/calc/runs
run(){ o=$R/op_id/T$1_$2; [ -f $o/run_info.json ] || python3 run_pilot2.py --init $2 --lam 1.93 --P 0.735 --T $1 --N 900 --sweeps 100000 --analyze-every 20000 --snap-every 50000 --no-sk --out $o > $R/logs/opid_$1_$2.log 2>&1; }
( for K in A B rows; do run 0.04 $K; run 0.08 $K; done ) &
( for K in hexlat dodeca; do run 0.04 $K; run 0.08 $K; done ) &
wait; echo JOBD_DONE

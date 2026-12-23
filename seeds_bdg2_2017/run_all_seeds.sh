#!/bin/bash
# BDG2 2017 extra seeds (CPU). Starts after the BNC fits have finished, to limit CPU contention; two origins at a time.
cd "$(dirname "$0")"
PY="../../.venv-stage2/Scripts/python.exe"
until [ -f ../T1A_unseen/bnc/outputs_2017-10-01/experts/meter0/receipt.json ] && [ -f ../T1A_unseen/bnc/outputs_2017-10-01/experts/meter3/receipt.json ]; do sleep 60; done
echo "$(date '+%F %T') starting extra-seed refits"
one(){ "$PY" -X utf8 -u run_bdg_seeds.py "$1" > "logs/seeds_$1.log" 2>&1 || echo "FAILED $1"; }
one 2017-01-01 & one 2017-04-01 & wait
one 2017-07-01 & one 2017-10-01 & wait
echo "$(date '+%F %T') ALL_SEEDS_DONE: $(ls bdg2017/*/meter*_seed2026101[01].parquet 2>/dev/null | wc -l) of 32 files"

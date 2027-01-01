#!/bin/sh
# Recomputes every result file and the tables from the stored scores in rerun/. No raw trace and no training is needed.
set -e
cd "$(dirname "$0")"; export RERUN="${RERUN:-$(cd ../rerun && pwd)}"; export OMP_NUM_THREADS=1
echo '{}' > "$RERUN/res4.json"; echo '{}' > "$RERUN/pol4.json"
M=gbdt,mlp,rf,cnn,lstm,logreg,cross TAGS=1 python3 res4b.py            # protocols, budgets, calibration, feature removal, policies
python3 res4c.py; for W in 0.25 1.0 2.0; do WIN=$W python3 res4c.py; WIN=$W python3 res4d.py; done   # cel protocol, window length
python3 ext4.py; python3 swap4.py; python3 chk6.py; python3 chk7.py; python3 chk8.py    # units, equal false alarms, threshold exchange, weights, checks
python3 a_fact.py gbdt,mlp > "$RERUN/matched_2x2.txt"                  # matched 2x2 design
python3 make_tables.py "$RERUN" ../tables; python3 text_values.py "$RERUN" ../tables; python3 fig4.py

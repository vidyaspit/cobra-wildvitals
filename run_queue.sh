#!/bin/bash
# Robustness study queue: each line = TAG | DATA folder | CAL_DAYS | METHODS
cd "$(dirname "$0")"
D=/home/claude/journal/data
SENS="fever,personal_z,iforest,raw_gbm,cobra"
FULL="fever,personal_z,iforest,raw_mlp,raw_gbm,cobra_pop,cobra_nobeh,cobra_notemp,cobra,cobra_oracle"
while IFS='|' read -r TAG DIR CALD METH; do
  [ -z "$TAG" ] && continue
  [ -f results/results_${TAG}.json ] && { echo "skip $TAG"; continue; }
  echo "=== $TAG start $(date +%T)"
  DATA_DIR=$D/$DIR CAL_DAYS=$CALD METHODS=${!METH} TAG=$TAG python3 experiment.py 0 > ../logs/${TAG}.log 2>&1
  echo "=== $TAG done $(date +%T)"
done <<'EOF'
seed7|base_s7|7|FULL
seed99|base_s99|7|FULL
signal_0.75|signal_0.75|7|SENS
signal_0.5|signal_0.5|7|SENS
noise_1.5|noise_1.5|7|SENS
noise_2.0|noise_2.0|7|SENS
missing_3.0|missing_3.0|7|SENS
indvar_2.0|indvar_2.0|7|SENS
drift_3.0|drift_3.0|7|SENS
cal_5|base_s2026|5|SENS
cal_3|base_s2026|3|SENS
EOF
echo "QUEUE FINISHED $(date +%T)"

#!/bin/bash
export PYTHONNOUSERSITE=1
echo $(which python)

python scripts/compute_metrics.py \
--generations ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/mistralai/Ministral-3-14B-Reasoning-2512 \
--output ${CSR_WORK}/reasoning-behavior/baseline_eval/ms/mistralai/Ministral-3-14B-Reasoning-2512/base-ms-Ministral-3-14B.jsonl \
--model mistralai/Ministral-3-14B-Reasoning-2512 \
--language ms > parsing-out/baseline/ms/base-ms-Ministral-3-14B.txt
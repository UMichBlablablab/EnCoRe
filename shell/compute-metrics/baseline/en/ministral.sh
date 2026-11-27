python scripts/compute_metrics.py \
--generations ${CSR_WORK}/reasoning-behavior/baseline_eval/en/mistralai/Ministral-3-14B-Reasoning-2512 \
--output ${CSR_WORK}/reasoning-behavior/baseline_eval/en/mistralai/Ministral-3-14B-Reasoning-2512/base-en-mistralai-Ministral-3-14B-Reasoning-2512.jsonl \
--model mistralai/Ministral-3-14B-Reasoning-2512 \
--language en > parsing-out/baseline/en/base-en-mistralai-Ministral-3-14B-Reasoning-2512.txt
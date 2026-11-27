
# Hindi
python scripts/plot_mt_artifacts.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-hi-answers-corrected.jsonl \
    figures/mt-outputs/hi-answer.png \
    --field translation \
    --language hi

python scripts/plot_mt_artifacts.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified.jsonl \
    figures/mt-outputs/hi-thinking.png \
    --field translation \
    --language hi

# Indonesian
python scripts/plot_mt_artifacts.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-id-answers.jsonl \
    figures/mt-outputs/id-answer.png \
    --field translation \
    --language id

python scripts/plot_mt_artifacts.py \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/hi/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2hi-verified.jsonl \
    figures/mt-outputs/id-thinking.png \
    --field translation \
    --language id

# Igbo
# python scripts/plot_corruption.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ig-answers.jsonl \
#     figures/mt-outputs/ig-answer.png \
#     --field translation

# # Malay
# python scripts/plot_corruption.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-ms-answers.jsonl \
#     figures/mt-outputs/ms-answer.png \
#     --field translation

# python scripts/plot_corruption.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/ms/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2ms-verified.jsonl \
#     figures/mt-outputs/ms-thinking.png \
#     --field translation

# # Swahili
# python scripts/plot_corruption.py \
#     ${CSR_WORK}/reasoning-behavior/sft_data/langbridge/en/Qwen/Qwen3-Next-80B-A3B-Thinking/gmmlu-en-verified-with-sw-answers.jsonl \
#     figures/mt-outputs/sw-answer.png \
#     --field translation
cat ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part0.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part1.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part2.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-part2_1.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-part2_2.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part3.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part4.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part5.jsonl \
    ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-last-4685_part6.jsonl \
    > ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all.jsonl

python utils/dedup.py \
    --input_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all.jsonl \
    --output_jsonl ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped.jsonl \
    --key id

wc -l ${CSR_WORK}/reasoning-behavior/sft_data/native-bridge/yo/Qwen/Qwen3-Next-80B-A3B-Thinking/qwen3-next-80b-a3b-thinking-gmmlu-en2yo-verified-all-deduped.jsonl

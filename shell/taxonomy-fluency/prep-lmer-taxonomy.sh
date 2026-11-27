# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "ar.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-ar.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "ar.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-ar.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/ar-scored.jsonl \
    data/fluency_output/ar-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "ar" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-ar.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-ar.jsonl \
    --word_lid data/fluency_output/ar-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "bn.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-bn.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "bn.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-bn.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/bn-scored.jsonl \
    data/fluency_output/bn-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "bn" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-bn.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-bn.jsonl \
    --word_lid data/fluency_output/bn-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "de.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-de.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "de.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-de.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/de-scored.jsonl \
    data/fluency_output/de-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "de" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-de.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-de.jsonl \
    --word_lid data/fluency_output/de-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "es.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-es.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "es.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-es.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/es-scored.jsonl \
    data/fluency_output/es-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "es" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-es.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-es.jsonl \
    --word_lid data/fluency_output/es-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "fr.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-fr.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "fr.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-fr.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/fr-scored.jsonl \
    data/fluency_output/fr-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "fr" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-fr.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-fr.jsonl \
    --word_lid data/fluency_output/fr-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs.jsonl | \
#     grep "hi.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-hi.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-outputs.jsonl | \
#     grep "hi.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-hi.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/hi-scored.jsonl \
    data/fluency_output/hi-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "hi" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/fluency/fluency-outputs-hi.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ar-bn-de-es-fr-hi/acc/accuracy-hi.jsonl \
    --word_lid data/fluency_output/hi-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "id.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-id.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "id.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-id.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/id-scored.jsonl \
    data/fluency_output/id-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "id" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-id.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-id.jsonl \
    --word_lid data/fluency_output/id-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "it.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-it.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "it.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-it.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/it-scored.jsonl \
    data/fluency_output/it-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "it" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-it.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-it.jsonl \
    --word_lid data/fluency_output/it-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "ja.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-ja.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "ja.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-ja.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/ja-scored.jsonl \
    data/fluency_output/ja-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "ja" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-ja.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-ja.jsonl \
    --word_lid data/fluency_output/ja-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "ko.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-ko.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "ko.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-ko.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/ko-scored.jsonl \
    data/fluency_output/ko-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "ko" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-ko.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-ko.jsonl \
    --word_lid data/fluency_output/ko-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "my.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-my.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "my.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-my.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/my-scored.jsonl \
    data/fluency_output/my-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "my" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-my.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-my.jsonl \
    --word_lid data/fluency_output/my-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs.jsonl | \
#     grep "pt.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-pt.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-outputs.jsonl | \
#     grep "pt.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-pt.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/pt-scored.jsonl \
    data/fluency_output/pt-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "pt" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/fluency/fluency-outputs-pt.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/id-it-ja-ko-my-pt/acc/accuracy-pt.jsonl \
    --word_lid data/fluency_output/pt-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs.jsonl | \
#     grep "ru.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-ru.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-outputs.jsonl | \
#     grep "ru.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-ru.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/ru-scored.jsonl \
    data/fluency_output/ru-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "ru" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-ru.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-ru.jsonl \
    --word_lid data/fluency_output/ru-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs.jsonl | \
#     grep "sw.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-sw.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-outputs.jsonl | \
#     grep "sw.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-sw.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/sw-scored.jsonl \
    data/fluency_output/sw-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "sw" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-sw.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-sw.jsonl \
    --word_lid data/fluency_output/sw-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs.jsonl | \
#     grep "th.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-th.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-outputs.jsonl | \
#     grep "th.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-th.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/th-scored.jsonl \
    data/fluency_output/th-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "th" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-th.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-th.jsonl \
    --word_lid data/fluency_output/th-word-lid.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs.jsonl | \
#     grep "yo.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-yo.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-outputs.jsonl | \
#     grep "yo.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-yo.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/yo-scored.jsonl \
    data/fluency_output/yo-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "yo" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-yo.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-yo.jsonl \
    --word_lid data/fluency_output/yo-word-lid.jsonl
    
# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs.jsonl | \
#     grep "zh.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-zh.jsonl

# cat ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-outputs.jsonl | \
#     grep "zh.jsonl" \
#     > ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-zh.jsonl

python scripts/prep_lmer_data.py \
    data/fluency_output/zh-scored.jsonl \
    data/fluency_output/zh-scored-lmer.jsonl \
    --condition "Baseline" \
    --language "zh" \
    --fluency_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/fluency/fluency-outputs-zh.jsonl \
    --accuracy_ratings ${CSR_WORK}/reasoning-behavior/fluency_output/ru-sw-th-yo-zh/acc/accuracy-zh.jsonl \
    --word_lid data/fluency_output/zh-word-lid.jsonl
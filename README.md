# Think Multilingual, Not Harder: A Framework for Analyzing and Teaching Code-Switched Reasoning

Code to reproduce the results of *Think Multilingual, Not Harder*: the Code-Switched Reasoning corpus (CoRe) and its taxonomy of code-switching behaviors, the fine-tuning framework and its extended corpus (EnCoRe), and the statistical analyses and figures.

This repository holds the code, data for small-scale analyses, and results of the statistical modeling described in the paper. The reasoning traces, SFT datasets and LLM evaluation outputs are released as the [EnCoRe dataset](https://huggingface.co/datasets/Blablablab/EnCoRe); [Data](#data) shows how to plug it into this code.

**Adapters:** [https://huggingface.co/collections/Blablablab/encore-framework-for-code-switched-reasoning](https://huggingface.co/collections/Blablablab/encore-framework-for-code-switched-reasoning)

**Website:** [https://emlinking.github.io/encore/](https://emlinking.github.io/encore/)

**AI Use Statement:** We used AI tools to assist in the development of this codebase and its documentation.

## Setup

```bash
conda env create -f environment.lid.cuda12.yaml
cp env.example.sh env.sh && $EDITOR env.sh && source env.sh
```

- **Environment variables.** Every launcher and script reads the variables documented in `env.example.sh` (`CSR_ROOT`, `CSR_WORK`, `CSR_WORK2`, `HF_HOME`, `LLAMA_FACTORY_DIR`, `CONDA_SH`). Source `env.sh` before running anything. The figure,
  regression and table commands below only need R or Python and no environment variables.
- **Python packages.** `environment.lid.cuda12.yaml` covers inference, judging and the tests.
  Word-level language identification (`scripts/get_word_lid.py`) also needs `lingua-language-detector`,
  `fasttext`, `GlotScript`, `jieba`, `nagisa`, `pythainlp`, `myanmar_words`, `nlp-id` and
  `indic-nlp-library`. Launchers that run the Qwen3.5-27B judge activate a separate
  environment named `qwen35` (a vLLM version recent enough to serve that model); create it
  yourself or edit the `conda activate` line.
- **R** (version 4.x) with `lme4`, `lmerTest`, `broom.mixed`, `car`, `dplyr`, `tidyr`, `stringr`,
  `jsonlite`, `ggplot2`, `cowplot` and `testthat` for regressions and figures.
- **Paths in config files.** The training configs under `yaml/` and the file lists
  (`shell/**/*.txt`) contain the same variables. Run
  `bash shell/render-paths.sh` once after sourcing `env.sh` to write your values into them.
- **SFT** uses [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). The released SFT sets
  come with their own `dataset_info.json` (see [Data](#data)); datasets you rebuild with
  `shell/build-datasets/` must be registered in LLaMA-Factory's `data/dataset_info.json`.
- **Slurm.** Launchers under `shell/` are `sbatch` scripts should be submitted from the repository root; logs go to `slurm-out/`. Adjust
  `--partition`, `--gres` and `conda activate <env>` lines for your use case.
- **Credentials**: `HF_TOKEN` (required for gated models),
  `OPENAI_API_KEY` (used to access DeepSeek-R1 through its OpenAI-compatible API; see
  `scripts/global_mmlu_pilot.py`), a Gemini API key and a Google Cloud service-account
  (see `scripts/classify_reasoning_types_batch.py`, the topic modeling notebook).

## Data

The [EnCoRe dataset](https://huggingface.co/datasets/Blablablab/EnCoRe) holds the CoRe and EnCoRe
reasoning traces with their code-switching metrics, the SFT training sets and the evaluation
split. `shell/fetch-encore.sh` downloads it and links it into the paths this code reads:

```bash
bash shell/fetch-encore.sh                # evaluation outputs + CoRe rows: all the regressions need
bash shell/fetch-encore.sh --only sft     # SFT training sets (about 3 GB)
bash shell/fetch-encore.sh --only all     # everything (about 5 GB)
bash shell/fetch-encore.sh --link-only --dir /path/to/EnCoRe   # link a copy you already have
```

The release goes to `data-release/` (or `$ENCORE_DIR`, or `--dir`). Existing files are never
replaced; a path that already exists is reported and left alone.

| This code reads | Linked to (in the release) | Contents |
|---|---|---|
| `postprocessed-results-test-recoded-v2/` | `eval-outputs/<same name>/` | Global MMLU valid test outputs with code-switching metrics (61,737 rows) |
| `postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2/` | `eval-outputs/<same name>/` | valid Global PIQA test outputs with metrics (13,127 rows) |
| `postprocessed-results-gemma-recoded-v2/`, `postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2/` | `eval-outputs/<same name>/` | valid outputs of the Gemma-teacher experiment (Swahili, Qwen3-8B; 1,710 and 400 rows) |
| `taxonomy-lmer/` | `taxonomy/lmer/` | CoRe rows behind Fig. 2 (4,981 rows) |
| `data/fluency_output/`, `data/annotations/` | `taxonomy/fluency/`, `taxonomy/annotations/` | judge outputs, Gemini descriptions of code-switching patterns and their human evaluation |
| `data/nllb_eval.csv`, `data/seamless_eval.csv` | `misc/` | published MT scores behind `data/mt_quality.csv` |

**Valid responses.** Every analysis of the test outputs uses valid responses only: 74,864 of the
84,600 generated. A response is dropped if it never closes its reasoning (no `</think>`; 4,068
responses) or if no answer can be parsed from it (5,668). The release holds the valid rows;
`scripts/filter_invalid_responses.py` applies the rule to newly generated outputs. `gen_tokens` is the
response length in tokens of the model's own tokenizer.

**Fine-tuning on the released SFT sets.** The `dataset:` / `eval_dataset:` names in
`yaml/<task>/<lang>/<model>.yaml` are the keys of the release's `sft/train/dataset_info.json`,
so pointing LLaMA-Factory at that folder is enough:

```bash
bash shell/fetch-encore.sh --only sft
bash shell/render-paths.sh                       # once, writes your env.sh values into yaml/
llamafactory-cli train yaml/mt/sw/qwen3-8b.yaml dataset_dir=data-release/sft/train
```

**Names.** The paper, this code and the release name the six SFT tasks differently:

| Paper | Directory in `yaml/`, `shell/` | Release `sft/train/` | `condition` value in the evaluation outputs |
|---|---|---|---|
| (no fine-tuning) | `base` | – | `Base reasoning model` |
| English-language reasoning | `langbridge` | `langbridge` | `Fine-tune for reasoning in English` |
| Native-language reasoning | `native-bridge` | `native-bridge` | `Fine-tune to perform native-language reasoning` |
| Open-domain machine translation into English | `mt` | `mt` | `Fine-tune to perform machine translation` |
| Reasoning prompt translation into English | `parallel-prompts` | `pp` | `Fine-tune to translate reasoning prompts into English` |
| Strategically code-switched reasoning | `strategic-csw` | `strategic-csw` | `Fine-tune to perform strategically code-switched reasoning` |
| Synthetically code-switched reasoning | `synthetic-csw` | `synthetic-csw` | `Fine-tune to perform synthetically code-switched reasoning` |

`ENCORE_DIR=/path/to/EnCoRe python -m pytest tests/test_encore_release_compat.py` checks that a
download has the columns, condition names and dataset names this code expects.

## Reproducing the figures and tables

These commands read the CSVs in `results/`; no data download is needed. Outputs go to `figures/`.
`python scripts/check_paper_numbers.py` checks `results/` against the numbers printed in the paper.

| Paper item | Command or file |
|---|---|
| Fig. 2, left | `Rscript notebooks/taxonomy-heatmap-paper.R --in=results/taxonomy-lmer/taxonomy_heatmap_summary_boundary_rescored-v2-valid.csv --out=figures/taxonomy-lmer/fig2-left.pdf` |
| Fig. 2, right | `results/taxonomy-lmer/taxonomy_glmer_coefs_boundary_rescored-v2-valid.csv` (`analysis` = `adjusted`); the refit below draws the plot |
| Fig. 3, left | `Rscript notebooks/paper-forest-3panel.R --tag=final-rescored-valid` (*Pooled* panel) |
| Fig. 3, right | `Rscript notebooks/paper-heatmap-3panel.R --tag=final4heatmap-valid --matrix-tag=final4heatmap_matrix-valid --orient-tag=final-rescored-valid --scopes=pooled --focused --height=3.2` |
| Fig. 4 | `Rscript notebooks/paper-mediation-tokens.R` |
| Fig. 5, left | `Rscript notebooks/paper-forest-3panel.R --tag=gemma-plus-noteacher-nointra-nomatrix-rescore-valid --analysis=adjusted --allow-missing-terms` (*Pooled* panel) |
| Fig. 5, right | `Rscript notebooks/paper-heatmap-3panel.R --tag=gemma-plus-noteacher4heatmap-valid --orient-tag=gemma-plus-noteacher-nointra-nomatrix-rescore-valid --dv-analysis=full --orient-analysis=adjusted --omit-rows=intra_reasoning_csw --scopes=pooled --focused` |
| Table 7, accuracy effects | `results/pooled-lmer/pooled_glmer_mediation_mediation-boot500-rescored-valid.csv` (`by` = `(all)`; ×100 for percentage points; intervals in `boot.conf.low` / `boot.conf.high`) |
| Table 7, tokens generated | `results/token-usage/token_fits_valid.csv` |
| Table 8 | `results/accuracy-appendix/accuracy_appendix.tex` |
| Human evaluation of the code-switching descriptions | `notebooks/human_sample.ipynb` |
| Topic model (CoRe taxonomy) | `notebooks/DiscoverCodeSwitchingBehaviors.ipynb`, `topic_model/` |
| Fluency judge validation | `results/fluency-validation/fluency_judge_validation.tex`, from `scripts/analyze_fluency_validation.py` |

Figures 2, 3 and 5 were restyled by hand for the paper: the values are the same, but Figures 3 and 5
show a subset of the behaviors these scripts plot.

### Refitting the regressions and tables

Run `bash shell/fetch-encore.sh` first (see [Data](#data)). `pooled-lmer.R` overwrites an existing
tag, so pick a new `--tag` to keep the shipped results. The full fits take hours on 8 cores.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MMLU=postprocessed-results-test-recoded-v2
PIQA=postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2
FIT="Rscript notebooks/pooled-lmer.R --coding=boundary --mt-variant=en2xx"

# Fig. 3, left (shipped tag: final-rescored-valid)
$FIT --mmlu-dir=$MMLU --piqa-dir=$PIQA --include-matrix-lang \
    --drop-covariates=condition,empty_reasoning --skip-unadjusted --skip-dv-models --tag=my-final

# Fig. 3, right (final4heatmap-valid, final4heatmap_matrix-valid)
$FIT --mmlu-dir=$MMLU --piqa-dir=$PIQA --skip-unadjusted --skip-adjusted --fast-glmer --tag=my-heatmap
$FIT --mmlu-dir=$MMLU --piqa-dir=$PIQA --skip-unadjusted --skip-adjusted --fast-glmer \
    --dv-models=matrix_english,matrix_other --tag=my-heatmap_matrix

# Fig. 4 (a, c) and Table 7, accuracy effects (mediation-boot500-rescored-valid)
$FIT --mmlu-dir=$MMLU --piqa-dir=$PIQA --include-matrix-lang --drop-covariates=train_exs,empty_reasoning \
    --scopes=pooled --mediation-boot=500 --skip-r2 --skip-dv-models --tag=my-mediation --cores=8

# Fig. 4 (b) and Table 7, tokens generated (about a minute)
Rscript notebooks/token-usage.R --out=results/token-usage/my-token-fits.csv

# Table 8
python scripts/compile_accuracy_appendix.py --results-dir results/my-accuracy-appendix

# Fig. 5, left (gemma-plus-noteacher-nointra-nomatrix-rescore-valid)
bash shell/output-analysis/gemma-teacher/link-no-teacher-conditions.sh
GEMMA="--mmlu-dir=postprocessed-results-gemma-plus-noteacher/global-mmlu --piqa-dir=postprocessed-results-gemma-plus-noteacher/global-piqa"
$FIT $GEMMA --drop-covariates=condition,empty_reasoning,cmi_w,train_exs,intra_reasoning_csw \
    --vif-mode=off --skip-unadjusted --skip-dv-models --tag=my-gemma

# Fig. 5, right (gemma-plus-noteacher4heatmap-valid)
$FIT $GEMMA --drop-covariates=train_exs --vif-mode=off --skip-unadjusted --skip-adjusted --tag=my-gemma-heatmap

# Fig. 2
Rscript notebooks/taxonomy-lmer-recoded.R --in-dir=taxonomy-lmer --tag=my-core
```

The Fig. 2 regression in the paper uses 5,477 traces. 496 of them come from UniMoral, whose license
does not allow redistribution, so a refit on the released 4,981 rows gives close but not identical
estimates.

The release already contains recoded, rescored and filtered rows. `scripts/recode_csw_rows.py`,
`recode_taxonomy_rows.py`, `rescore_global_mmlu.py`, `rescore_mmlu_prox_taxonomy.py`,
`filter_invalid_responses.py` and `build_response_table.py` (token counts) are only needed for outputs
you generate with the pipeline below.

## Pipeline

| Stage | Where to get started | Description and/or main scripts for this stage |
|---|---|---|
| 1. CoRe dataset generation | `scripts/evaluate_bbeh.py`, `scripts/RQ1.py`–`RQ4.py` (UniMoral), `scripts/evaluate_mmlu_prox_lite.py`, `scripts/global_mmlu_pilot*.py`, `scripts/gemini_gmmlu.py`, `shell/data-generation/` | vLLM or API inference |
| 2. Taxonomy development | `scripts/ingest_data.py` → `prep_classification_data.py` → `classify_reasoning_types_batch.py` (Gemini 2.5 Flash) → `notebooks/DiscoverCodeSwitchingBehaviors.ipynb` (BERTopic) → `notebooks/human_sample.ipynb` (human evaluation) | descriptions of code-switching patterns, clustered into the taxonomy |
| 3. Computing code-switching metrics on CoRe | `shell/taxonomy-fluency/` | `lid.py` (Qwen3.5-27B judge), `get_word_lid.py`, `count_csw.py`, `gather_csw.py`, `prep_lmer_data.py` |
| 4. Synthesizing SFT data (EnCoRe) | `shell/data-generation/global-mmlu/`, `shell/build-datasets/<task>/<lang>/` | `build_evaluation.py`, `prompt_global_mmlu.py`, `translate_reasoning_answers.py`, `curate_*.py`, `build_language_parallel_prompts.py`, `filter_csw.py` |
| 5. Fine-tuning on EnCoRe | `shell/sft/<task>/<lang>/` with `yaml/<task>/<lang>/` | LLaMA-Factory |
| 6. Evaluation on EnCoRe | `shell/eval/`, `shell/launch-global-piqa-array.sh` | `evaluate_reasoning.py` |
| 7. Scoring eval outputs | `shell/compute-metrics*/`, `shell/run-compute-metrics-*.sh` | `compute_metrics.py`, `answer_parsing.py` |
| 8. Output analysis | `shell/output-analysis/`, `shell/run-*-global-piqa-nonparallel.sh` | `lid.py`, `get_word_lid.py`, `prep_lmer_data.py`, `recode_csw_rows.py`, `rescore_global_mmlu.py`, `filter_invalid_responses.py` |
| 9. Regressions and figures | `notebooks/*.R` | see the table above |
| Validation | `shell/lid-validation/`, `shell/fluency-validation/` | `validate_lid.py`, `validate_word_lid.py`, `prep_fluency_validation.py`, `analyze_fluency_validation.py` |

SFT task directory names are listed under [Data](#data). Languages: Amharic (`am`), Hindi
(`hi`), Igbo (`ig`), Indonesian (`id`), Malay (`ms`), Swahili (`sw`), Yoruba (`yo`), all code-switched with
English (`en`). Baseline non-fine-tuned models: DeepSeek-R1-Distill-Llama-8B, Phi-4-reasoning,
and Qwen3-8B.

Each script documents its flags in its header or `--help`. The `.txt` files next to
the output-analysis launchers list the generation files each job reads.

## Contents

Included in this repo:
- `data/mt_quality.csv`, `data/reasoning-test/` (the Global MMLU test split used for
  evaluation), `data/lid-validation/` (language-identification validation set).
- `results/`: regression coefficients, mediation effects, token-usage effects and accuracy tables behind the paper.
- `topic_model/`: the BERTopic model and its visualization as a dendrogram, used during exploratory data analysis when developing the code-switching behavior taxonomy.

In the [EnCoRe dataset](https://huggingface.co/datasets/Blablablab/EnCoRe) (see [Data](#data)):
- Instance-level model evaluation outputs with code-switching metrics computed on them
  (`postprocessed-results-*`, `taxonomy-lmer`).
- SFT datasets and the validation split (`eval-split/reasoning-eval/`, as Parquet; this code's
  `data/reasoning-eval/` is the same split saved with `datasets.save_to_disk` by
  `scripts/build_evaluation.py`).
- The Gemini descriptions, human evaluation and judge outputs (`data/annotations/`,
  `data/fluency_output/`).

Not included, but reproducible with this pipeline: fine-tuned adapters, raw per-question
generation files, and the intermediate language-identification and judge outputs
(`${CSR_WORK}/reasoning-behavior/...`).

## Tests

```bash
bash tests/run-tests.sh      # R (testthat) and Python (pytest) unit tests; no GPU needed
```

## How to cite this work

```bash
@misc{lin2026thinkmultilingualharderframework,
      title={Think Multilingual, Not Harder: A Framework for Analyzing and Teaching Code-Switched Reasoning}, 
      author={Eleanor M. Lin and David Jurgens},
      year={2026},
      eprint={2604.15490},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2604.15490}, 
}
```

## License

MIT for the code (see `LICENSE`). Third-party code and data are listed in
`THIRD_PARTY_NOTICES.md`.

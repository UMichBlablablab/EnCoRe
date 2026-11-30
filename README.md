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
bash shell/fetch-encore.sh                # evaluation outputs + CoRe rows (about 2.2 GB): all the regressions need
bash shell/fetch-encore.sh --only sft     # SFT training sets (about 2.8 GB)
bash shell/fetch-encore.sh --only all     # everything (about 13 GB)
bash shell/fetch-encore.sh --link-only --dir /path/to/EnCoRe   # link a copy you already have
```

The release goes to `data-release/` (or `$ENCORE_DIR`, or `--dir`). Existing files are never
replaced; a path that already exists is reported and left alone.

| This code reads | Linked to (in the release) | Contents |
|---|---|---|
| `postprocessed-results-test-recoded-v2/` | `eval-outputs/<same name>/` | Global MMLU test outputs with code-switching metrics (66,706 rows) |
| `postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2/` | `eval-outputs/<same name>/` | Global PIQA test outputs with metrics (13,826 rows) |
| `postprocessed-results-test-full/`, `postprocessed-results-global-piqa-nonparallel-translated-instructions-full/` | `eval-outputs/<same name>/` | every test output, including truncated generations (accuracy tables and marginal effects) |
| `postprocessed-results-gemma-recoded-v2/`, `postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2/` | `eval-outputs/<same name>/` | Gemma-teacher experiment (Swahili, Qwen3-8B) |
| `taxonomy-lmer/` | `taxonomy/lmer/` | CoRe rows behind Fig. 2 |
| `data/fluency_output/`, `data/annotations/` | `taxonomy/fluency/`, `taxonomy/annotations/` | judge outputs and Gemini annotations read by the exploratory notebooks |
| `data/nllb_eval.csv`, `data/seamless_eval.csv` | `misc/` | published MT scores behind `data/mt_quality.csv` |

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
| (no fine-tuning) | `base` | – | `Baseline non-fine-tuned reasoning model` |
| English-language reasoning | `langbridge` | `langbridge` | `Fine-tune for reasoning in English` |
| Native-language reasoning | `native-bridge` | `native-bridge` | `Fine-tune to perform native-language reasoning` |
| Open-domain machine translation into English | `mt` | `mt` | `Fine-tune to perform machine translation` |
| Reasoning prompt translation into English | `parallel-prompts` | `pp` | `Fine-tune to translate reasoning prompts into English` |
| Strategically code-switched reasoning | `strategic-csw` | `strategic-csw` | `Fine-tune to perform strategically code-switched reasoning` |
| Synthetically code-switched reasoning | `synthetic-csw` | `synthetic-csw` | `Fine-tune to perform synthetically code-switched reasoning` |

`ENCORE_DIR=/path/to/EnCoRe python -m pytest tests/test_encore_release_compat.py` checks that a
download has the columns, condition names and dataset names this code expects.

## Reproducing the figures and tables

These commands read the CSVs in `results/`; no data download is needed.
Outputs go to `figures/`.

| Paper item | Command | Output |
|---|---|---|
| Taxonomy heatmap (Fig. 2, left) | `Rscript notebooks/taxonomy-heatmap-paper.R --in=results/taxonomy-lmer/taxonomy_heatmap_summary_boundary_rescored-v2.csv --out=figures/taxonomy-lmer/taxonomy_behaviors_heatmap_boundary_rescored-v2_paper.pdf` | the `--out` file |
| Behaviors vs. accuracy, CoRe (Fig. 2, right) | coefficients in `results/taxonomy-lmer/taxonomy_glmer_coefs_boundary_rescored-v2.csv`; the plot is drawn by the refit, see below | `taxonomy_behaviors_forest_boundary_<tag>.pdf` |
| Behaviors vs. accuracy, EnCoRe (Fig. 3, and the 3-panel appendix version) | `Rscript notebooks/paper-forest-3panel.R --tag=final-rescored --analysis=adjusted_vif-dropped` | `forest-3panel-adjusted_vif-dropped-en2xx_final-rescored.pdf` |
| SFT task → behavior heatmap (Fig. 4) | `Rscript notebooks/paper-heatmap-3panel.R --tag=final4heatmap --orient-tag=final-rescored --scopes=pooled --focused --height=3.2` | `heatmap-3panel-..._final-rescored_pooled_narrative_est_focused.pdf` |
| SFT task → behavior heatmap (appendix) | `Rscript notebooks/paper-heatmap-3panel.R --tag=final4heatmap --orient-tag=final-rescored --hatch-ns` | `heatmap-3panel-..._final-rescored_hatched.pdf` |
| Low-resource language accuracy gains and mediation (Fig. 5) | `Rscript notebooks/paper-effect-mediation-4panel.R --contrasts-tag=ames-resource-native-rescored --mediation-tag=mediation-boot500-rescored` | `effect-mediation-4panel_ames-resource-native-rescored_mediation-boot500-rescored.pdf` |
| Gemma-teacher forest plot (appendix) | `Rscript notebooks/paper-forest-3panel.R --tag=gemma-plus-noteacher-nointra-nomatrix-rescore --analysis=adjusted --allow-missing-terms` | `forest-3panel-adjusted-en2xx_gemma-plus-noteacher-nointra-nomatrix-rescore.pdf` |
| Gemma-teacher heatmap (appendix) | `Rscript notebooks/paper-heatmap-3panel.R --tag=gemma-plus-noteacher4heatmap --orient-tag=gemma-plus-noteacher-nointra-nomatrix-rescore --dv-analysis=full --orient-analysis=adjusted --omit-rows=intra_reasoning_csw --scopes=global-mmlu --hatch-ns` | `heatmap-3panel-..._gemma-plus-noteacher-nointra-nomatrix-rescore_global-mmlu_hatched.pdf` |
| Average marginal effects by resource level | `Rscript notebooks/pooled-lmer-ames.R --tag=ames-resource-rescored --analysis=interaction` | `ame-condition-by-resource-interaction_ames-resource-rescored.pdf` |
| Accuracy tables (appendix) | `results/accuracy-appendix-paper/*.tex`, from `scripts/compile_accuracy_appendix.py` and `scripts/compile_english_appendix.py` (see below) | |
| Mediation analysis tables (appendix) | the `ACME`, `ADE` and `Total Effect` rows of `results/pooled-lmer/pooled_glmer_mediation_mediation-boot500-rescored.csv` (probability scale; ×100 for percentage points; bootstrap intervals in `boot.conf.low` / `boot.conf.high`) | |
| Fluency judge validation table | `results/fluency-validation/fluency_judge_validation.tex`, from `scripts/analyze_fluency_validation.py` | |

We performed additional manual restyling of some of these figures for the paper, to ensure readability and compactness. The Fig. 2 forest plot is
`taxonomy_behaviors_forest_boundary_<tag>.pdf` without its title, and the Fig. 3
forest plot is the *Pooled* panel of `forest-3panel-adjusted_vif-dropped-en2xx_final-rescored.pdf`.
The BERTopic dendrogram in the appendix is `topic_model/csw_hierarchy_dendrogram.html`
(written by `notebooks/DiscoverCodeSwitchingBehaviors.ipynb`), saved as a static image.

### Refitting the regressions and tables

Run `bash shell/fetch-encore.sh` first (see [Data](#data)). Each command writes
`results/pooled-lmer/*_<tag>.csv`; an existing tag is overwritten, so pick a new `--tag` to keep
the shipped results. The full fits take hours on 8 cores.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MMLU=postprocessed-results-test-recoded-v2
PIQA=postprocessed-results-global-piqa-nonparallel-translated-instructions-recoded-v2
Rscript notebooks/pooled-lmer.R --print-formulas          # preview the models; all flags are in the file header

# Behaviors -> accuracy (Fig. 3); shipped as tag final-rescored
Rscript notebooks/pooled-lmer.R --coding=boundary --mmlu-dir=$MMLU --piqa-dir=$PIQA \
    --mt-variant=en2xx --include-matrix-lang --drop-covariates=condition,empty_reasoning \
    --skip-unadjusted --skip-dv-models --tag=my-final

# Mediation analysis with cluster bootstrap (Fig. 5 b, d); shipped as tag mediation-boot500-rescored
Rscript notebooks/pooled-lmer.R --coding=boundary --mmlu-dir=$MMLU --piqa-dir=$PIQA \
    --mt-variant=en2xx --include-matrix-lang --drop-covariates=train_exs,empty_reasoning \
    --scopes=pooled --mediation-boot=500 --skip-r2 --skip-dv-models --tag=my-mediation --cores=8

# Gemma teacher only; shipped as tag gemma-rescored
Rscript notebooks/pooled-lmer.R --mmlu-dir=postprocessed-results-gemma-recoded-v2 \
    --piqa-dir=postprocessed-results-gemma-global-piqa-nonparallel-translated-instructions-recoded-v2 \
    --coding=boundary --mt-variant=en2xx --include-matrix-lang \
    --drop-covariates=condition,empty_reasoning,cmi_w,train_exs --vif-mode=off \
    --skip-unadjusted --skip-dv-models --tag=my-gemma

# Gemma teacher plus the conditions without teacher demonstrations (base, mt, pp);
# shipped as tag gemma-plus-noteacher-nointra-nomatrix-rescore
bash shell/output-analysis/gemma-teacher/link-no-teacher-conditions.sh
Rscript notebooks/pooled-lmer.R --mmlu-dir=postprocessed-results-gemma-plus-noteacher/global-mmlu \
    --piqa-dir=postprocessed-results-gemma-plus-noteacher/global-piqa \
    --coding=boundary --mt-variant=en2xx \
    --drop-covariates=condition,empty_reasoning,cmi_w,train_exs,intra_reasoning_csw --vif-mode=off \
    --skip-unadjusted --skip-dv-models --tag=my-gemma-plus

# Accuracy tables (appendix); the output equals results/accuracy-appendix-paper/ for these two datasets
python scripts/compile_accuracy_appendix.py --mmlu-postprocessed postprocessed-results-test-full \
    --piqa-translated-postprocessed postprocessed-results-global-piqa-nonparallel-translated-instructions-full \
    --results-dir results/my-accuracy-appendix

# CoRe: taxonomy code-switching behaviors regression (Fig. 2, right)
Rscript notebooks/taxonomy-lmer-recoded.R --in-dir=taxonomy-lmer --tag=my-core
```

The release already contains the recoded rows, so `scripts/recode_csw_rows.py`,
`scripts/recode_taxonomy_rows.py` and `scripts/rescore_mmlu_prox_taxonomy.py` are only needed when
you regenerate model outputs with the pipeline below.

## Pipeline

| Stage | Where to get started | Description and/or main scripts for this stage |
|---|---|---|
| 1. CoRe dataset generation | `scripts/evaluate_bbeh.py`, `scripts/RQ1.py`–`RQ4.py` (UniMoral), `scripts/evaluate_mmlu_prox_lite.py`, `scripts/global_mmlu_pilot*.py`, `scripts/gemini_gmmlu.py`, `shell/data-generation/` | vLLM or API inference |
| 2. Taxonomy development | `scripts/ingest_data.py` → `prep_classification_data.py` → `classify_reasoning_types_batch.py` (Gemini 2.5 Flash brainstorming and annotation) → `notebooks/DiscoverCodeSwitchingBehaviors.ipynb` (BERTopic) → `notebooks/AnalyzeCodeswitchingAnnotations.ipynb`, `notebooks/human_sample.ipynb`, `utils/visualize_*.py` | exploratory analysis behind the taxonomy |
| 3. Computing code-switching metrics on CoRe | `shell/taxonomy-fluency/` | `lid.py` (Qwen3.5-27B judge), `get_word_lid.py`, `count_csw.py`, `gather_csw.py`, `prep_lmer_data.py` |
| 4. Synthesizing SFT data (EnCoRe) | `shell/data-generation/global-mmlu/`, `shell/build-datasets/<task>/<lang>/` | `build_evaluation.py`, `prompt_global_mmlu.py`, `translate_reasoning_answers.py`, `curate_*.py`, `build_language_parallel_prompts.py`, `filter_csw.py` |
| 5. Fine-tuning on EnCoRe | `shell/sft/<task>/<lang>/` with `yaml/<task>/<lang>/` | LLaMA-Factory |
| 6. Evaluation on EnCoRe | `shell/eval/`, `shell/launch-global-piqa-array.sh` | `evaluate_reasoning.py` |
| 7. Scoring eval outputs | `shell/compute-metrics*/`, `shell/run-compute-metrics-*.sh` | `compute_metrics.py`, `answer_parsing.py` |
| 8. Output analysis | `shell/output-analysis/`, `shell/run-*-global-piqa-nonparallel.sh` | `lid.py`, `get_word_lid.py`, `prep_lmer_data.py`, `recode_csw_rows.py` |
| 9. Regressions and figures | `notebooks/*.R` | see the table above |
| Validation | `shell/lid-validation/`, `shell/fluency-validation/` | `validate_lid.py`, `validate_word_lid.py`, `prep_fluency_validation.py`, `analyze_fluency_validation.py` |

SFT task directory names are listed under [Data](#data). Languages: Amharic (`am`), Hindi
(`hi`), Igbo (`ig`), Indonesian (`id`), Malay (`ms`), Swahili (`sw`), Yoruba (`yo`), all code-switched with
English (`en`). Baseline non-fine-tuned models: DeepSeek-R1-Distill-Llama-8B, Phi-4-reasoning,
and Qwen3-8B.

Each script documents its own flags in its header or `--help`. The `.txt` files next to
the output-analysis launchers list the generation files each job reads.

## Contents

Included in this repo:
- `data/mt_quality.csv`, `data/reasoning-test/` (the Global MMLU test split used for
  evaluation), `data/lid-validation/` (language-identification validation set).
- `results/`: regression coefficients, marginal effects, mediation analysis results and accuracy tables for the statistical models and analyses used in the paper.
- `topic_model/`: the BERTopic model and its visualization as a dendrogram, used during exploratory data analysis when developing the code-switching behavior taxonomy.

In the [EnCoRe dataset](https://huggingface.co/datasets/Blablablab/EnCoRe) (see [Data](#data)):
- Instance-level model evaluation outputs with code-switching metrics computed on them
  (`postprocessed-results-*`, `taxonomy-lmer`).
- SFT datasets and the validation split (`eval-split/reasoning-eval/`, as Parquet; this code's
  `data/reasoning-eval/` is the same split saved with `datasets.save_to_disk` by
  `scripts/build_evaluation.py`).
- The annotation files read by the exploratory notebooks (`data/annotations/`,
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

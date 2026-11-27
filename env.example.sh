# Copy to env.sh, edit, and `source env.sh` before running anything in this repository.
# Then run `bash shell/render-paths.sh` once (see README).

# Root of this project. Slurm scripts are submitted from here (`sbatch shell/...`).
export CSR_ROOT="$(pwd)"

# Scratch space for model generations, SFT data and judge outputs (hundreds of GB).
export CSR_WORK="/path/to/scratch/code-switching"
# Second scratch area used by the Gemma teacher generalization experiment and fluency judge validation runs
# (may be the same directory as CSR_WORK).
export CSR_WORK2="/path/to/scratch/csw"

# Hugging Face cache; base models and fine-tuned adapters are read from and written here
export HF_HOME="/path/to/hf-cache"
export HF_DATASETS_CACHE="$HF_HOME"
export HF_HUB_CACHE="$HF_HOME"

# Download of the EnCoRe dataset release (https://huggingface.co/datasets/Blablablab/EnCoRe).
# shell/fetch-encore.sh writes it here and links it into this repository; default data-release/.
export ENCORE_DIR="$CSR_ROOT/data-release"

# Checkout of https://github.com/hiyouga/LLaMA-Factory (SFT); its data/dataset_info.json
# must register the datasets built by shell/build-datasets/.
export LLAMA_FACTORY_DIR="/path/to/LLaMA-Factory"

# conda's shell hook, e.g. ~/miniconda3/etc/profile.d/conda.sh
export CONDA_SH="/path/to/conda/etc/profile.d/conda.sh"

# Credentials
export HF_TOKEN=""          # gated Hugging Face models
export HF_USER=""           # only for scripts/sft.py uploads
# Gemini / Vertex AI and DeepSeek keys are read by the taxonomy scripts; see README.

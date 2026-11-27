#!/bin/bash
#SBATCH --job-name=en-lid      # Job name
#SBATCH --output=slurm-out/slurm-%j-en-lid.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH --gpus=8
#SBATCH --time=00-01:00:00
#SBATCH --partition=gpu

##### Number of total processes 
echo "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX "
echo "Nodelist:= " $SLURM_JOB_NODELIST
echo "Number of nodes:= " $SLURM_JOB_NUM_NODES
echo "Ntasks per node:= "  $SLURM_NTASKS_PER_NODE
echo "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX "

# Environment Loader
source "${CONDA_SH}"
conda activate csr-lid
export PYTHONPATH=${CSR_ROOT}

# ******************* These are read internally it seems ***********************************
# ******** Master port, address and world size MUST be passed as variables for DDP to work 
# export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
# export WORLD_SIZE=$(($SLURM_NNODES * $SLURM_NTASKS_PER_NODE))
# echo "MASTER_PORT"=$MASTER_PORT
# echo "WORLD_SIZE="$WORLD_SIZE

# master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
# export MASTER_ADDR=$master_addr
# echo "MASTER_ADDR="$MASTER_ADDR
# export GPUS_PER_NODE=$SLURM_GPUS
# echo "GPUS_PER_NODE="$GPUS_PER_NODE
# ******************************************************************************************

start_time=$(date +%s)


echo "Annotating languages of reasoning"

python scripts/lid.py \
  data/fluency_output/en.jsonl \
  --max_tokens 4096 \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct \
  --output_dir data/fluency_output/en \
  --temperature 0.7 \
  --top_p 0.8 \
  --top_k 20 \
  --min_p 0 \
  --language en \
  --task lid

echo "Postprocessing LID results"
python scripts/postprocess_lid.py \
  data/fluency_output/en/lid-outputs.jsonl \
  data/fluency_output/en/lid-outputs-post.jsonl

end_time=$(date +%s)
elapsed=$((end_time - start_time))

printf "Elapsed time: %02d:%02d:%02d\n" $(($elapsed / 3600)) $((($elapsed / 60) % 60)) $(($elapsed % 60))
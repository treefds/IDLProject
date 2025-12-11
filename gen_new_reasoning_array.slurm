#!/bin/bash
#SBATCH --job-name=gen_reasoning_array
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:h100-80:1
#SBATCH --mem=20GB
#SBATCH --time=48:00:00
#SBATCH --partition=GPU-shared
#SBATCH --account=
#SBATCH --array=0-7

# set -euo pipefail

echo "=========================================="
echo "Reasoning Chain Generation (Shard ${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT})"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_JOB_NODELIST}"
echo "Start Time: $(date)"
echo "=========================================="

module load anaconda3
module load cuda/12.6.1
conda activate /ocean/projects/cis250230p/shared/conda_envs/envs/feature_extraction

MODEL_SRC="/ocean/projects/cis250230p/shared/checkpoints/Qwen/Qwen3-30B-A3B-Instruct-2507"
MODEL_LOCAL="${SLURM_TMPDIR:-/tmp}/Qwen3-30B-A3B-Instruct-2507"

echo "Staging model to ${MODEL_LOCAL} ..."
mkdir -p "${MODEL_LOCAL}"
rsync -a --info=progress2 "${MODEL_SRC}/" "${MODEL_LOCAL}/"
echo "Model staged."

SPLITS=("train" "dev" "eval")
DATA_DIR="/ocean/projects/cis250230p/rchen13/artifacts"

for split in "${SPLITS[@]}"; do
    INPUT_FILE="${DATA_DIR}/new_asv_split/paired_features_${split}.jsonl"
    OUTPUT_DIR="${DATA_DIR}/new_reasoning/${split}"
    OUTPUT_FILE="${OUTPUT_DIR}/reasoning_chains_${split}_shard${SLURM_ARRAY_TASK_ID}.jsonl"
    
    echo ""
    echo "Processing split: ${split}"
    echo "Input: ${INPUT_FILE}"
    echo "Output: ${OUTPUT_FILE}"
    
    mkdir -p "${OUTPUT_DIR}"
    python /ocean/projects/cis250230p/rchen13/scripts/gen_new_reasoning.py \
        --input "${INPUT_FILE}" \
        --output "${OUTPUT_FILE}" \
        --model_path "${MODEL_LOCAL}" \
        --shard_index "${SLURM_ARRAY_TASK_ID}" \
        --num_shards "${SLURM_ARRAY_TASK_COUNT}" \
        --flush_every 5
done

echo ""
echo "=========================================="
echo "Job ${SLURM_JOB_ID} shard ${SLURM_ARRAY_TASK_ID} completed at $(date)"
echo "=========================================="



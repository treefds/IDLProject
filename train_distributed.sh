#!/bin/bash
#SBATCH --job-name=multimodal-llama
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-gpu=5
#SBATCH --time=47:59:00
#SBATCH --account=cis250230p

# Change to code directory
cd /ocean/projects/cis250230p/shared/train/llama

# Create logs directory
mkdir -p logs
mkdir -p checkpoints/multimodal

# Load modules (adjust based on PSC's module system)
module purge
module load cuda/12.1
module load anaconda3

# Activate conda environment
source activate llama

# Set environment variables for distributed training
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500
export WORLD_SIZE=4

# Print info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Master: $MASTER_ADDR:$MASTER_PORT"

# Run single GPU training with Q-Former (Llama frozen)
python train_multimodal_hf.py \
    --train_data /ocean/projects/cis250230p/shared/data/audio_judgment/train_dataset_no_features.jsonl \
    --val_data /ocean/projects/cis250230p/shared/data/audio_judgment/dev_dataset_no_features.jsonl \
    --llama_model /ocean/projects/cis250230p/shared/train/llama3.2-3b \
    --audio_encoder microsoft/wavlm-base-plus \
    --output_dir checkpoints/multimodal \
    --batch_size 8 \
    --gradient_accumulation_steps 2 \
    --num_epochs 3 \
    --lr 1e-4 \
    --num_workers 4 \
    --max_audio_len 5.0 \
    --freeze_llama \
    --use_qformer \
    --num_query_tokens 32 \
    --qformer_layers 6

echo "Training completed!"

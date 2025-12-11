#!/bin/bash
#SBATCH --job-name=LLAMA-Unfreeze-ShortCOT
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --gpus=h100-80:1
#SBATCH --cpus-per-gpu=5
#SBATCH --time=24:00:00
#SBATCH --account=cis250230p

# Change to code directory
cd /ocean/projects/cis250230p/pchang4/IDLProject


mkdir -p checkpoints/multimodal_totalzero

# Load modules (adjust based on PSC's module system)
module purge
module load cuda/12.6
module load anaconda3

# Activate conda environment
source activate /ocean/projects/cis250230p/shared/envs/fish-speech

# # Set environment variables for distributed training
# export MASTER_ADDR=$(hostname)
# export MASTER_PORT=29500
export WORLD_SIZE=1

# Print info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Master: $MASTER_ADDR:$MASTER_PORT"

# Run single GPU training with Q-Former (Llama frozen)
python train_multimodal_hf.py \
    --train_data /ocean/projects/cis250230p/rchen13/artifacts/new_zeroshot_chats/train_eval_pa_asvspoof_cot.jsonl \
    --val_data /ocean/projects/cis250230p/rchen13/artifacts/new_zeroshot_chats/dev_pa_asvspoof_cot.jsonl \
    --llama_model /ocean/projects/cis250230p/shared/train/llama3.2-1b \
    --audio_encoder microsoft/wavlm-base-plus \
    --output_dir checkpoints/multimodal_totalzero \
    --batch_size 8 \
    --gradient_accumulation_steps 2 \
    --num_epochs 6 \
    --lr 1e-4 \
    --num_workers 4 \
    --max_seq_len 1200 \
    --max_audio_len 5.0 \
    --use_qformer \
    --num_query_tokens 32 \
    --qformer_layers 6 
echo "Training completed!"
#    --freeze_llama \ removed


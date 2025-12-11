"""
Example usage of CoT-augmented Deepfake Detection Model (inference and training).
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from model.cot_model import CoTDeepfakeModel, CoTModelOutput
from model.mapper import TransformerMapper
from model.logger import create_logger


def example_inference():
    """Example: Inference with CoT model."""
    print("=== CoT Model Inference Example ===\n")
    
    # Create logger to track prompts and reasoning
    logger = create_logger(
        log_dir="./logs",
        log_level="INFO",
        log_to_console=True,
        log_to_file=True,
        log_prompts=True,      # Enable prompt logging
        log_features=False,    # Disable detailed feature logging
        log_reasoning=True     # Enable reasoning output logging
    )
    print(f"Logger created. Log files:")
    print(f"  Main log: {logger.get_log_file()}")
    print(f"  Prompt log: {logger.get_prompt_log_file()}\n")
    
    # Initialize LLM
    llm_model = GPT2LMHeadModel.from_pretrained("gpt2")
    llm_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    llm_tokenizer.pad_token = llm_tokenizer.eos_token
    
    # Initialize model
    model = CoTDeepfakeModel(
        audio_encoder_type="wavlm",  # or "hubert", "whisper"
        audio_encoder_name="microsoft/wavlm-base",
        llm_model=llm_model,
        llm_tokenizer=llm_tokenizer,
        prefix_length=40,
        mapper_class=TransformerMapper,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    model.eval()
    
    # Create dummy audio data (batch_size=1, 1 second at 16kHz)
    audio_s1 = torch.randn(1, 16000)  # Speaker 1
    audio_s2 = torch.randn(1, 16000)  # Speaker 2
    
    # Forward pass
    with torch.no_grad():
        output = model.forward(
            audio_s1=audio_s1,
            audio_s2=audio_s2,
            sample_rate=16000
        )
    
    # Results
    print(f"Classification logits: {output.logits}")
    print(f"Predicted class: {torch.argmax(output.logits, dim=1)}")
    print(f"Rationale: {output.rationale}")
    print(f"Verdict: {output.verdict}")
    print()
    print(f"Check log files for detailed prompts and reasoning:")
    print(f"  Main log: {logger.get_log_file()}")
    print(f"  Prompt log: {logger.get_prompt_log_file()}\n")


def example_training():
    """Example: Training with CoT model."""
    print("=== CoT Model Training Example ===\n")
    
    # Create logger to track prompts and training
    logger = create_logger(
        log_dir="./logs",
        log_level="INFO",
        log_to_console=True,
        log_to_file=True,
        log_prompts=True,      # Enable prompt logging for training
        log_features=False,
        log_reasoning=True
    )
    print(f"Logger created. Log files:")
    print(f"  Main log: {logger.get_log_file()}")
    print(f"  Prompt log: {logger.get_prompt_log_file()}\n")
    
    # Initialize LLM
    llm_model = GPT2LMHeadModel.from_pretrained("gpt2")
    llm_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    llm_tokenizer.pad_token = llm_tokenizer.eos_token
    
    # Initialize model
    model = CoTDeepfakeModel(
        audio_encoder_type="wavlm",
        llm_model=llm_model,
        llm_tokenizer=llm_tokenizer,
        prefix_length=40,
        mapper_class=TransformerMapper,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    model.train()
    
    # Create dummy data
    audio_s1 = torch.randn(2, 16000)  # Batch size 2
    audio_s2 = torch.randn(2, 16000)
    labels = torch.tensor([0, 1])  # 0=authentic, 1=deepfake
    
    # Target features (for reconstruction loss)
    target_features = torch.randn(2, 50)  # Feature dimension = 50
    
    # Target rationales (for next-token prediction loss)
    target_rationales = [
        "F0 mean diff: 12.5 Hz; jitter: 0.002; Based on these features, I think this is authentic.",
        "F0 mean diff: 45.3 Hz; jitter: 0.001; f1/f2 smoothness: 0.05; This appears to be deepfake."
    ]
    
    # Forward pass
    output = model.forward(
        audio_s1=audio_s1,
        audio_s2=audio_s2,
        sample_rate=16000,
        labels=labels,
        target_rationales=target_rationales,
        target_features=target_features
    )
    
    # Compute loss
    losses = model.compute_loss(
        output=output,
        labels=labels,
        target_rationales=target_rationales,
        target_features=target_features
    )
    
    # Log losses
    loss_dict = {
        'cls_loss': losses['cls_loss'].item(),
        'tok_loss': losses['tok_loss'].item(),
        'feat_loss': losses['feat_loss'].item(),
        'total_loss': losses['total_loss'].item()
    }
    logger.log_losses(losses=loss_dict, step=1, epoch=1)
    
    print("Training losses:")
    print(f"  Classification loss: {loss_dict['cls_loss']:.4f}")
    print(f"  Token prediction loss: {loss_dict['tok_loss']:.4f}")
    print(f"  Feature reconstruction loss: {loss_dict['feat_loss']:.4f}")
    print(f"  Total loss: {loss_dict['total_loss']:.4f}")
    print()
    
    # Backward pass
    losses['total_loss'].backward()
    
    print("Training step completed.")
    print(f"\nCheck log files for detailed prompts and reasoning:")
    print(f"  Main log: {logger.get_log_file()}")
    print(f"  Prompt log: {logger.get_prompt_log_file()}")


if __name__ == "__main__":
    print("CoT Deepfake Detection Model Examples\n")
    print("=" * 50)
    
    # Run inference example
    example_inference()

    
    # Run training example
    example_training()


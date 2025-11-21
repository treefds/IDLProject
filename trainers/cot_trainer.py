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

from tqdm import tqdm

from model.cot_model import CoTDeepfakeModel, CoTModelOutput
from model.mapper import TransformerMapper
from model.logger import create_logger

class COTTrainer:
    def __init__(self):
        self.logger = logger = create_logger(
            log_dir="./logs",
            log_level="INFO",
            log_to_console=True,
            log_to_file=True,
            log_prompts=True,
            log_features=False,
            log_reasoning=True
        )

        print(f"Logger created. Log files:")
        print(f"  Main log: {logger.get_log_file()}")
        print(f"  Prompt log: {logger.get_prompt_log_file()}\n")
        
        # Initialize LLM
        self.llm_model = GPT2LMHeadModel.from_pretrained("gpt2")
        self.llm_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CoTDeepfakeModel(
            audio_encoder_type="wavlm",
            llm_model=self.llm_model,
            llm_tokenizer=self.llm_tokenizer,
            prefix_length=40,
            mapper_class=TransformerMapper,
            device=self.device
        )

        self.config = {
            "max_epochs": 10
        }

    def train(self, train_loader, val_loader):
        for epoch in range(self.config["max_epochs"]):
            self._train_epoch(train_loader, epoch)
            self._inference(val_loader)

            # Save checkpoint?
            print("how to save ckpt?")


    
    def _train_epoch(self, dataloader, epoch=0):
        """
        Train one epoch.
        """
        self.model.train()

        for step, batch in enumerate(bar := tqdm(dataloader)):
            target_features, target_rationales, audio_s1, audio_s2, labels = batch
            # target_features: [B, feat_dim]
            # target_rationales: list[B, *] where each is a string (!)
            # audio_s1: [B, seqlen_s1]
            # audio_s2: [B, seqlen_s2]
            # labels: [B, ]  in {0, 1} where 0=authentic, 1=fake

            target_features = target_features.to(self.device)
            audio_s1 = audio_s1.to(self.device)
            audio_s2 = audio_s2.to(self.device)
            labels = labels.to(self.device)

            # Loss!
            output = self.model.forward(
                audio_s1=audio_s1,
                audio_s2=audio_s2,
                sample_rate=16000,
                labels=labels,
                target_rationales=target_rationales,
                target_features=target_features
            )
            losses = self.model.compute_loss(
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
            self.logger.log_losses(losses=loss_dict, step=step, epoch=epoch)
            
            # print("Training losses:")
            # print(f"  Classification loss: {loss_dict['cls_loss']:.4f}")
            # print(f"  Token prediction loss: {loss_dict['tok_loss']:.4f}")
            # print(f"  Feature reconstruction loss: {loss_dict['feat_loss']:.4f}")
            # print(f"  Total loss: {loss_dict['total_loss']:.4f}")
            # print()
            
            # Backward pass
            losses['total_loss'].backward()
            
            # print("Training step completed.")
            # print(f"\nCheck log files for detailed prompts and reasoning:")
            # print(f"  Main log: {logger.get_log_file()}")
            # print(f"  Prompt log: {logger.get_prompt_log_file()}")

            cls_loss = loss_dict['cls_loss']
            tok_loss = loss_dict['tok_loss']
            feat_loss = loss_dict['feat_loss']
            # tot_loss = loss_dict['total_loss']

            bar.set_description(f"loss: cls {cls_loss:.3f} | tok {tok_loss:.3f} | feat {feat_loss:.3f}")

    def _inference(self, dataloader):
        self.model.eval()

        # EXAMPLE

        for step, batch in enumerate(bar := tqdm(dataloader)):
            _, _, audio_s1, audio_s2, labels = batch
            audio_s1 = audio_s1.to(self.device)
            audio_s2 = audio_s2.to(self.device)
            labels = labels.to(self.device)

            with torch.no_grad():
                output = self.model.forward(
                    audio_s1=audio_s1,
                    audio_s2=audio_s2,
                    sample_rate=16000
                )
            
            # Results
            print(f"Classification logits: {output.logits}")
            print(f"Predicted class: {torch.argmax(output.logits, dim=1)}")
            print(f"Rationale: {output.rationale}")
            print(f"Verdict: {output.verdict}")

            break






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


    




if __name__ == "__main__":
    print("CoT Deepfake Detection Model Examples\n")
    print("=" * 50)
    
    # Run inference example
    example_inference()

    


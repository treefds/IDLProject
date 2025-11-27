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
from torch.utils.data import DataLoader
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

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0001)
        self.scaler = torch.amp.grad_scaler.GradScaler()

        self.config = {
            "max_epochs": 10
        }

    def train(self, train_loader, val_loader):
        for epoch in range(self.config["max_epochs"]):
            self._train_epoch(train_loader, epoch)
            self._inference(val_loader)

            # Save checkpoint?
            print("save ckpt")

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
            }

            torch.save(checkpoint, "checkpoint-last.pth")


    
    def _train_epoch(self, dataloader, epoch=0):
        """
        Train one epoch.
        """
        self.model.train()

        for step, batch in enumerate(bar := tqdm(dataloader)):
            target_features, target_rationales, audio_s1, audio_s2, labels = batch
            # target_features: [B, feat_dim]
            # target_rationales: list[B, *] where each is a string (!)
            # audio_s1: [B, 1, seqlen_s1]
            # audio_s2: [B, 1, seqlen_s2]
            # labels: [B, ]  in {0, 1} where 0=authentic, 1=fake

            if target_features:
                target_features = target_features.to(self.device)
            audio_s1 = audio_s1.to(self.device)
            audio_s2 = audio_s2.to(self.device)
            labels = labels.to(self.device)

            
            with torch.autocast(device_type=self.device, dtype=torch.float16):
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
                self.scaler.scale(losses['total_loss']).backward()

                # Only update weights after accumulating enough gradients
                if True:
                    self.scaler.step(self.optimizer)
                    # if not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    #     self.scheduler.step()
                    self.scaler.update()
                    self.optimizer.zero_grad()
                
                if step % 150 == 149:
                    
                    token_ids = torch.argmax(output.rationale_logits[:4], dim=-1)
                    generated_text = [f"\033[95m[{_i}]\033[0m " + self.model.tokenizer.decode(seq, skip_special_tokens=True) for _i, seq in enumerate(token_ids)]
                    print(f"Pesudo Generated Text at {epoch}, {step}:\n", "\n".join(generated_text))


                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                    }
                    print(f"temp ckpt: {epoch}/{step}")
                    torch.save(checkpoint, f"checkpoint-{epoch}-latest.pth")

            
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





    

if __name__ == "__main__":
    from utils.dataloaders import COTDataset
    
    train_dataset = COTDataset(None, "/ocean/projects/cis250230p/shared/data/reasoning/train", 1)
    # val_dataset = COTDataset(None, "/ocean/projects/cis250230p/shared/data/reasoning/train/reasoning_chains_train_shard1.jsonl", 0.001)
    print(len(train_dataset))
    # print(len(val_dataset))
    
    train_loader    = DataLoader(
        dataset     = train_dataset,
        batch_size  = 16,
        shuffle     = True,
        num_workers = 4,
        pin_memory  = True,
        collate_fn  = train_dataset.collate_fn
    )

    cot_trainer = COTTrainer()

    cot_trainer.train(train_loader, train_loader)


    


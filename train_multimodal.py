#!/usr/bin/env python3
"""
Training script for multimodal Llama with dual audio inputs
for deepfake detection and speaker recognition.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from pathlib import Path
from typing import Dict, List
import argparse
from tqdm import tqdm

from llama import Tokenizer
from llama.model import Transformer, ModelArgs
from llama.multimodal_model import MultimodalLlama
from llama.audio_encoder import AudioEncoder


class AudioDeepfakeDataset(Dataset):
    """
    Dataset for audio deepfake detection and speaker recognition.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: Tokenizer,
        audio_encoder: AudioEncoder,
        max_seq_len: int = 512,
    ):
        """
        Initialize the dataset.

        Args:
            data_path (str): Path to JSONL data file
            tokenizer (Tokenizer): Llama tokenizer
            audio_encoder (AudioEncoder): Audio encoder for processing audio
            max_seq_len (int): Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.audio_encoder = audio_encoder
        self.max_seq_len = max_seq_len

        # Load data
        print(f"Loading data from {data_path}")
        self.data = []
        with open(data_path, 'r') as f:
            for line in f:
                self.data.append(json.loads(line))
        print(f"Loaded {len(self.data)} examples")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load audio files
        audio1_path = item['authentic_audio']
        audio2_path = item['unknown_audio']

        # Process audio
        audio1_features = self.audio_encoder.encode_audio(audio1_path).squeeze(0)
        audio2_features = self.audio_encoder.encode_audio(audio2_path).squeeze(0)

        # Tokenize conversation
        # Format: <audio1> <audio2> User: {prompt}\nAssistant: {response}
        prompt = item['prompt']
        response = item['response']

        # Create instruction format
        text = f"User: {prompt}\nAssistant: {response}"

        # Tokenize
        tokens = self.tokenizer.encode(text, bos=True, eos=True)

        # Truncate if too long
        if len(tokens) > self.max_seq_len:
            tokens = tokens[:self.max_seq_len]

        # Pad if too short
        padding_length = self.max_seq_len - len(tokens)
        if padding_length > 0:
            tokens = tokens + [0] * padding_length

        tokens = torch.tensor(tokens, dtype=torch.long)

        # Create labels (shift by 1 for next token prediction)
        labels = tokens.clone()
        # Mask padding tokens in labels
        labels[labels == 0] = -100

        return {
            'audio1_features': audio1_features,
            'audio2_features': audio2_features,
            'input_ids': tokens[:-1],  # Input is all tokens except last
            'labels': labels[1:],  # Labels is all tokens except first
        }


def collate_fn(batch):
    """Custom collate function for batching."""
    audio1_features = torch.stack([item['audio1_features'] for item in batch])
    audio2_features = torch.stack([item['audio2_features'] for item in batch])
    input_ids = torch.stack([item['input_ids'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])

    return {
        'audio1_features': audio1_features,
        'audio2_features': audio2_features,
        'input_ids': input_ids,
        'labels': labels,
    }


def train_epoch(
    model: MultimodalLlama,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler,
    epoch: int,
):
    """Train for one epoch."""
    model.train()
    # Keep Whisper and Llama in eval mode if frozen
    if model.audio_encoder.freeze_whisper:
        model.audio_encoder.whisper.eval()
    if model.freeze_llama:
        model.llama.eval()

    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for batch_idx, batch in enumerate(progress_bar):
        # Move to device
        audio1_features = batch['audio1_features'].to(device)
        audio2_features = batch['audio2_features'].to(device)
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass with mixed precision
        with autocast():
            logits = model(
                audio1_features=audio1_features,
                audio2_features=audio2_features,
                tokens=input_ids,
                start_pos=0,
            )

            # Compute loss (only on non-prefix tokens)
            # logits shape: [batch, seq_len + prefix_len, vocab_size]
            # We need to align with labels which don't include prefix
            # Get only the text token logits
            prefix_len = logits.shape[1] - input_ids.shape[1]
            text_logits = logits[:, prefix_len:, :]  # [batch, seq_len, vocab_size]

            # Flatten for cross entropy
            loss = nn.functional.cross_entropy(
                text_logits.reshape(-1, text_logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )

        # Backward pass
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description='Train multimodal Llama for audio deepfake detection')
    parser.add_argument('--train_data', type=str, required=True, help='Path to training data (JSONL)')
    parser.add_argument('--val_data', type=str, help='Path to validation data (JSONL)')
    parser.add_argument('--llama_dir', type=str, required=True, help='Path to Llama model directory')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to tokenizer model')
    parser.add_argument('--whisper_model', type=str, default='openai/whisper-medium', help='Whisper model name')
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Output directory for checkpoints')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--max_seq_len', type=int, default=512, help='Maximum sequence length')
    parser.add_argument('--save_every', type=int, default=1, help='Save checkpoint every N epochs')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = Tokenizer(model_path=args.tokenizer_path)

    # Load Llama model
    print("Loading Llama model...")
    # Load params
    with open(Path(args.llama_dir) / "params.json", "r") as f:
        params = json.loads(f.read())

    model_args: ModelArgs = ModelArgs(
        max_seq_len=args.max_seq_len,
        max_batch_size=args.batch_size,
        **params,
    )
    model_args.vocab_size = tokenizer.n_words

    # Initialize Llama
    llama_model = Transformer(model_args)

    # Load checkpoint
    checkpoint = torch.load(
        Path(args.llama_dir) / "consolidated.00.pth",
        map_location="cpu"
    )
    llama_model.load_state_dict(checkpoint, strict=False)
    llama_model = llama_model.to(device)

    # Create multimodal model
    print("Creating multimodal model...")
    model = MultimodalLlama(
        llama_model=llama_model,
        whisper_model=args.whisper_model,
        freeze_llama=True,
        freeze_whisper=True,
    )
    model = model.to(device)

    # Create datasets
    print("Creating datasets...")
    train_dataset = AudioDeepfakeDataset(
        data_path=args.train_data,
        tokenizer=tokenizer,
        audio_encoder=model.audio_encoder,
        max_seq_len=args.max_seq_len,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
    )

    # Optimizer (only projection parameters)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
    )

    # Mixed precision scaler
    scaler = GradScaler()

    # Training loop
    print("\nStarting training...")
    for epoch in range(1, args.num_epochs + 1):
        avg_loss = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            epoch=epoch,
        )
        print(f"Epoch {epoch}/{args.num_epochs} - Average Loss: {avg_loss:.4f}")

        # Save checkpoint
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()

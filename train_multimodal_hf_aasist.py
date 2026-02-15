#!/usr/bin/env python3
"""
Training script for multimodal Llama with dual audio inputs
for deepfake detection and speaker recognition.

This version uses HuggingFace transformers for Llama 3.1 support.
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.amp import autocast, GradScaler
from pathlib import Path
from typing import Dict, List, Optional
import argparse
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from llama.audio_encoder import AudioEncoder


class MultimodalLlamaHF(nn.Module):
    """
    Multimodal Llama model using HuggingFace transformers.
    Uses LLM to generate text for deepfake classification.
    """

    def __init__(
        self,
        llama_model_path: str,
        audio_encoder_model: str = "microsoft/wavlm-base-plus",
        freeze_llama: bool = True,
        freeze_audio_encoder: bool = True,
        max_audio_len: float = 5.0,
        torch_dtype: torch.dtype = torch.float16,
        gradient_checkpointing: bool = False,
        use_qformer: bool = False,
        num_query_tokens: int = 32,
        qformer_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Load Llama model from HuggingFace
        print(f"Loading Llama model from {llama_model_path}")
        # Use bfloat16 instead of float16 for training stability
        # Don't use device_map="auto" when training to avoid GradScaler issues
        if freeze_llama:
            self.llama = AutoModelForCausalLM.from_pretrained(
                llama_model_path,
                torch_dtype=torch_dtype,
                device_map="auto",
                trust_remote_code=True,
            )
        else:
            # For training, load without device_map and use bfloat16
            self.llama = AutoModelForCausalLM.from_pretrained(
                llama_model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
        self.llama_dim = self.llama.config.hidden_size  # 2048 for 1B

        # Enable gradient checkpointing for memory efficiency
        if gradient_checkpointing and not freeze_llama:
            print("Enabling gradient checkpointing for Llama")
            self.llama.gradient_checkpointing_enable()

        # Audio encoder (WavLM + optional Q-Former)
        self.audio_encoder = AudioEncoder(
            wavlm_model=audio_encoder_model,
            llama_dim=self.llama_dim,
            freeze_encoder=freeze_audio_encoder,
            max_audio_len=max_audio_len,
            use_qformer=use_qformer,
            num_query_tokens=num_query_tokens,
            qformer_layers=qformer_layers,
            dropout=dropout,
            audio_model="aasist",
        )

        # Freeze Llama if requested
        if freeze_llama:
            print("Freezing Llama parameters")
            for param in self.llama.parameters():
                param.requires_grad = False
        else:
            print("Llama parameters are TRAINABLE")

        self.freeze_llama = freeze_llama

        # Print trainable parameters
        self._print_trainable_parameters()

    def _print_trainable_parameters(self):
        trainable_params = 0
        all_params = 0
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"  Trainable: {name} ({param.numel():,} params)")

        print(f"\nTotal parameters: {all_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / all_params:.4f}%")

    def forward(
        self,
        audio_features: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        audio_features_2: Optional[torch.Tensor] = None,
        num_audio: int = 1,
    ):
        """
        Forward pass through the multimodal model.

        Args:
            audio_features: Audio waveform [batch, samples] (unknown_audio)
            input_ids: Text token indices [batch, seq_len]
            attention_mask: Attention mask [batch, seq_len]
            labels: Labels for computing LM loss [batch, seq_len]
            audio_features_2: Second audio waveform [batch, samples] (authentic_audio)
            num_audio: Number of audio inputs (1 or 2)

        Returns:
            dict with loss and logits
        """
        # Encode first audio input
        audio_embeds = self.audio_encoder(audio_features)  # [batch, audio_len, dim]

        # Encode second audio if num_audio == 2
        if num_audio == 2 and audio_features_2 is not None:
            audio_embeds_2 = self.audio_encoder(audio_features_2)
            # Concatenate both audio embeddings: [audio1 | audio2]
            audio_embeds = torch.cat([audio_embeds, audio_embeds_2], dim=1)

        prefix_len = audio_embeds.shape[1]

        # Get text embeddings
        text_embeds = self.llama.get_input_embeddings()(input_ids)

        # Concatenate: [audio_prefix | text_embeds]
        inputs_embeds = torch.cat([audio_embeds, text_embeds], dim=1)

        # Extend attention mask for audio prefix (all ones)
        batch_size = input_ids.shape[0]
        audio_attention = torch.ones(
            batch_size, prefix_len,
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )
        full_attention_mask = torch.cat([audio_attention, attention_mask], dim=1)

        # Forward through Llama
        outputs = self.llama(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )

        logits = outputs.logits  # [batch, prefix_len + seq_len, vocab_size]

        # Compute LM loss
        loss = None
        if labels is not None:
            # LM loss: only on text tokens (exclude audio prefix)
            text_logits = logits[:, prefix_len:-1, :]  # [batch, seq_len-1, vocab]
            shift_labels = labels[:, 1:]  # [batch, seq_len-1]

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                text_logits.reshape(-1, text_logits.size(-1)),
                shift_labels.reshape(-1)
            )

        return {"loss": loss, "logits": logits}


class AudioDeepfakeDataset(Dataset):
    """
    Dataset for audio deepfake detection and speaker recognition.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_seq_len: int = 512,
        max_audio_len: float = 5.0,
        sampling_rate: int = 16000,
        num_audio: int = 1,  # 1 = only unknown_audio, 2 = both audios
        deepfake_only: bool = True,  # True = deepfake detection, False = full task
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.sampling_rate = sampling_rate
        self.max_audio_samples = int(max_audio_len * sampling_rate)
        self.corrupted_count = 0
        self.num_audio = num_audio
        self.deepfake_only = deepfake_only

        # Load data
        print(f"Loading data from {data_path}")
        print(f"  num_audio: {num_audio}, deepfake_only: {deepfake_only}")
        self.data = []
        with open(data_path, 'r') as f:
            for line in f:
                self.data.append(json.loads(line))
        print(f"Loaded {len(self.data)} examples")

    def __len__(self):
        return len(self.data)

    def _load_audio(self, audio_path: str):
        """Load audio file and pad/truncate to fixed length."""
        import soundfile as sf
        import numpy as np

        # Load audio file
        audio, sr = sf.read(audio_path, dtype='float32')

        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        # Resample if necessary
        if sr != self.sampling_rate:
            import resampy
            audio = resampy.resample(audio, sr, self.sampling_rate)

        # Pad or truncate to fixed length
        if len(audio) > self.max_audio_samples:
            audio = audio[:self.max_audio_samples]
        elif len(audio) < self.max_audio_samples:
            padding = self.max_audio_samples - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)

        return torch.from_numpy(audio)

    def __getitem__(self, idx):
        # Try multiple indices to skip corrupted files
        max_attempts = 100
        for attempt in range(max_attempts):
            actual_idx = (idx + attempt) % len(self.data)
            item = self.data[actual_idx]

            try:
                # Load audio file(s)
                audio_features = self._load_audio(item['unknown_audio'])

                # Load second audio if num_audio == 2
                if self.num_audio == 2:
                    audio_features_2 = self._load_audio(item['authentic_audio'])
                else:
                    # Placeholder zeros for single audio mode
                    audio_features_2 = torch.zeros_like(audio_features)

                # Format text based on mode
                prompt = item['prompt']
                response = item['response']

                # For deepfake_only mode, we might want to simplify the prompt/response
                # For now, use the original prompt/response from data
                prompt_text = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}\n<|start_header_id|>assistant<|end_header_id|>\n"
                full_text = f"<|start_header_id|>user<|end_header_id|>{prompt}\n<|start_header_id|>assistant<|end_header_id|>\n{response}"

                # Tokenize full text for training loss
                encoded = self.tokenizer(
                    full_text,
                    max_length=self.max_seq_len,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )

                input_ids = encoded['input_ids'].squeeze(0)
                attention_mask = encoded['attention_mask'].squeeze(0)

                # Create labels (same as input_ids, but pad tokens are -100)
                labels = input_ids.clone()
                labels[attention_mask == 0] = -100

                # Tokenize prompt only for generation
                prompt_encoded = self.tokenizer(
                    prompt_text,
                    max_length=self.max_seq_len,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )

                return {
                    'audio_features': audio_features,
                    'audio_features_2': audio_features_2,
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels,
                    'prompt_ids': prompt_encoded['input_ids'].squeeze(0),
                    'prompt_attention_mask': prompt_encoded['attention_mask'].squeeze(0),
                    'response': response,
                }
            except Exception as e:
                self.corrupted_count += 1
                continue

        raise RuntimeError(f"Failed to load data after {max_attempts} attempts starting from index {idx}")


def collate_fn(batch):
    """Custom collate function for batching."""
    return {
        'audio_features': torch.stack([item['audio_features'] for item in batch]),
        'audio_features_2': torch.stack([item['audio_features_2'] for item in batch]),
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'labels': torch.stack([item['labels'] for item in batch]),
        'prompt_ids': torch.stack([item['prompt_ids'] for item in batch]),
        'prompt_attention_mask': torch.stack([item['prompt_attention_mask'] for item in batch]),
        'response': [item['response'] for item in batch],
    }


def train_epoch(
    model: MultimodalLlamaHF,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    epoch: int,
    device: torch.device,
    gradient_accumulation_steps: int = 1,
    use_amp: bool = True,
    num_audio: int = 1,
):
    """Train for one epoch with gradient accumulation."""
    model.train()

    # Keep frozen parts in eval mode
    if model.audio_encoder.freeze_encoder:
        model.audio_encoder.encoder.eval()
    if model.freeze_llama:
        model.llama.eval()

    total_loss = 0
    loss_cnt = 0
    optimizer.zero_grad()
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}", mininterval=3.0)

    # Determine dtype for autocast
    amp_dtype = torch.float16 if model.freeze_llama else torch.bfloat16

    for step, batch in enumerate(progress_bar):
        # Move to device
        audio_features = batch['audio_features'].to(device)
        audio_features_2 = batch['audio_features_2'].to(device) if num_audio == 2 else None
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass with mixed precision
        with autocast(device_type='cuda', dtype=amp_dtype, enabled=use_amp):
            outputs = model(
                audio_features=audio_features,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                audio_features_2=audio_features_2,
                num_audio=num_audio,
            )
            # Scale loss for gradient accumulation
            loss = outputs['loss'] / gradient_accumulation_steps

        # Backward pass (accumulate gradients)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Update weights every gradient_accumulation_steps
        if (step + 1) % gradient_accumulation_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * gradient_accumulation_steps

        loss_cnt += 1
        progress_bar.set_postfix({'loss': f"{loss.item() * gradient_accumulation_steps:.4f} | {total_loss / loss_cnt:.4f}"})

    # Handle remaining gradients if steps not divisible by accumulation
    if (step + 1) % gradient_accumulation_steps != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

    n = len(dataloader)
    return {'loss': total_loss / n}


def evaluate(
    model: MultimodalLlamaHF,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    num_audio: int = 1,
    deepfake_only: bool = True,
):
    """Evaluate model on validation set using text generation for classification."""
    model.eval()

    total_loss = 0
    correct = 0
    total = 0
    real_correct = 0
    real_total = 0
    fake_correct = 0
    fake_total = 0

    speaker_correct = 0
    speaker_total = 0
    speaker_same_correct = 0
    speaker_same_total = 0
    speaker_diff_correct = 0
    speaker_diff_total = 0

    progress_bar = tqdm(dataloader, desc="Evaluating", mininterval=3.0)

    # Determine dtype for autocast
    amp_dtype = torch.float16 if model.freeze_llama else torch.bfloat16

    loss_sum = 0.0
    loss_cnt = 0

    with torch.no_grad():
        for i_prog, batch in enumerate(progress_bar):
            # Move to device
            audio_features = batch['audio_features'].to(device)
            audio_features_2 = batch['audio_features_2'].to(device) if num_audio == 2 else None
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            responses = batch['response']

            # Compute loss
            with autocast(device_type='cuda', dtype=amp_dtype):
                outputs = model(
                    audio_features=audio_features,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    audio_features_2=audio_features_2,
                    num_audio=num_audio,
                )

            total_loss += outputs['loss'].item()

            # Generate text for classification accuracy
            prompt_ids = batch['prompt_ids'].to(device)
            prompt_attention_mask = batch['prompt_attention_mask'].to(device)

            # Get audio embeddings
            audio_embeds = model.audio_encoder(audio_features)
            if num_audio == 2 and audio_features_2 is not None:
                audio_embeds_2 = model.audio_encoder(audio_features_2)
                audio_embeds = torch.cat([audio_embeds, audio_embeds_2], dim=1)
            prefix_len = audio_embeds.shape[1]

            # Get prompt embeddings
            prompt_embeds = model.llama.get_input_embeddings()(prompt_ids)
            inputs_embeds = torch.cat([audio_embeds, prompt_embeds], dim=1)

            # Extend attention mask
            batch_size = prompt_ids.shape[0]
            audio_attention = torch.ones(
                batch_size, prefix_len,
                dtype=prompt_attention_mask.dtype,
                device=prompt_attention_mask.device
            )
            full_attention_mask = torch.cat([audio_attention, prompt_attention_mask], dim=1)

            # Generate response
            with autocast(device_type='cuda', dtype=amp_dtype):
                generated = model.llama.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=full_attention_mask,
                    max_new_tokens=1000,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            # Decode generated text and check for real/fake
            for i, gen_ids in enumerate(generated):
                gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).lower()
                gt_response = responses[i].lower()

                # Determine ground truth label
                gt_is_fake = 'speaker 2: deepfake' in gt_response

                # Determine predicted label
                pred_is_fake = 'speaker 2: deepfake' in gen_text

                # Determine ground truth for speaker relationship
                gt_speaker_relation = 'speaker relationship: different speakers' in gt_response
                pred_speaker_relation = 'speaker relationship: different speakers' in gen_text

                if i % 2 == 0:
                    print(f"[Fake: {int(gt_is_fake)}/{int(pred_is_fake)}][Diff: {int(gt_speaker_relation)}/{int(pred_speaker_relation)}][Sampled response]", gen_text)

                # Update metrics
                total += 1
                if gt_is_fake == pred_is_fake:
                    correct += 1

                if gt_is_fake:
                    fake_total += 1
                    if pred_is_fake:
                        fake_correct += 1
                else:
                    real_total += 1
                    if not pred_is_fake:
                        real_correct += 1
                
                # update speaker relationship metrics
                speaker_total += 1
                if gt_speaker_relation == pred_speaker_relation:
                    speaker_correct += 1
                if gt_speaker_relation:
                    speaker_diff_total += 1
                    if pred_speaker_relation:
                        speaker_diff_correct += 1
                else:
                    speaker_same_total += 1
                    if not pred_speaker_relation:
                        speaker_same_correct += 1


            loss_sum += outputs['loss'].item()
            loss_cnt += 1
            progress_bar.set_postfix({'loss': f"{outputs['loss'].item():.4f} | {loss_sum / loss_cnt :.4f} | racc {real_correct / real_total if real_total > 0 else 0} | facc {fake_correct / fake_total if fake_total > 0 else 0} | sacc {speaker_correct / speaker_total if speaker_total > 0 else 0} | ssacc {speaker_same_correct / speaker_same_total if speaker_same_total > 0 else 0} | sdacc {speaker_diff_correct / speaker_diff_total if speaker_diff_total > 0 else 0}"})

            if i_prog >= 100:  # Too many samples
                break

    n = len(dataloader)
    acc = correct / total if total > 0 else 0

    return {
        'loss': total_loss / loss_cnt,
        'acc': acc,
        'real_acc': real_correct / real_total if real_total > 0 else 0,
        'fake_acc': fake_correct / fake_total if fake_total > 0 else 0,
        'real_total': real_total,
        'fake_total': fake_total,
        'speaker_acc': speaker_correct / speaker_total if speaker_total > 0 else 0,
        'speaker_total': speaker_total,
        'speaker_same_acc': speaker_same_correct / speaker_same_total if speaker_same_total > 0 else 0,
        'speaker_same_total': speaker_same_total,
        'speaker_diff_acc': speaker_diff_correct / speaker_diff_total if speaker_diff_total > 0 else 0,
        'speaker_diff_total': speaker_diff_total,
    }


def main():
    parser = argparse.ArgumentParser(description='Train multimodal Llama for audio deepfake detection')
    parser.add_argument('--train_data', type=str, required=True, help='Path to training data (JSONL)')
    parser.add_argument('--val_data', type=str, help='Path to validation data (JSONL)')
    parser.add_argument('--llama_model', type=str, required=True, help='HuggingFace model path or name')
    parser.add_argument('--audio_encoder', type=str, default='microsoft/wavlm-base-plus', help='Audio encoder model')
    parser.add_argument('--output_dir', type=str, default='./checkpoints', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--max_seq_len', type=int, default=412, help='Maximum sequence length')
    parser.add_argument('--max_audio_len', type=float, default=5.0, help='Maximum audio length in seconds')
    parser.add_argument('--save_every', type=int, default=1, help='Save checkpoint every N epochs')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of dataloader workers')
    parser.add_argument('--freeze_llama', action='store_true', help='Freeze Llama parameters (default: trainable)')
    parser.add_argument('--gradient_checkpointing', action='store_true', help='Enable gradient checkpointing to save memory')
    parser.add_argument('--use_qformer', action='store_true', help='Use Q-Former for audio-text alignment')
    parser.add_argument('--num_query_tokens', type=int, default=32, help='Number of Q-Former query tokens')
    parser.add_argument('--qformer_layers', type=int, default=6, help='Number of Q-Former layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate for regularization')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay for regularization')
    parser.add_argument('--num_audio', type=int, default=1, choices=[1, 2], help='Number of audio inputs (1=unknown only, 2=both)')
    parser.add_argument('--deepfake_only', action='store_true', help='Deepfake detection only mode (default: full task)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume training from')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.llama_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create model
    print("Creating multimodal model...")
    model = MultimodalLlamaHF(
        llama_model_path=args.llama_model,
        audio_encoder_model=args.audio_encoder,
        freeze_llama=args.freeze_llama,
        freeze_audio_encoder=True,
        max_audio_len=args.max_audio_len,
        gradient_checkpointing=args.gradient_checkpointing,
        use_qformer=args.use_qformer,
        num_query_tokens=args.num_query_tokens,
        qformer_layers=args.qformer_layers,
        dropout=args.dropout,
    )

    # Move model to device
    if args.freeze_llama:
        # With device_map="auto", Llama is already on GPU
        llama_device = next(model.llama.parameters()).device
        model.audio_encoder = model.audio_encoder.to(llama_device)
    else:
        # Without device_map, need to move entire model to GPU
        llama_device = device
        model = model.to(device)

    # Create dataset
    print("Creating dataset...")
    train_dataset = AudioDeepfakeDataset(
        data_path=args.train_data,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        max_audio_len=args.max_audio_len,
        num_audio=args.num_audio,
        deepfake_only=args.deepfake_only,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers > 0 else None,
        persistent_workers=True if args.num_workers > 0 else False,
    )

    # Create validation dataset if provided
    val_loader = None
    if args.val_data:
        print("Creating validation dataset...")
        val_dataset = AudioDeepfakeDataset(
            data_path=args.val_data,
            tokenizer=tokenizer,
            max_seq_len=args.max_seq_len,
            max_audio_len=args.max_audio_len,
            num_audio=args.num_audio,
            deepfake_only=args.deepfake_only,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            prefetch_factor=2 if args.num_workers > 0 else None,
            persistent_workers=True if args.num_workers > 0 else False,
        )

    # Optimizer (trainable parameters) with weight decay
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Mixed precision scaler - only use for frozen Llama (fp16)
    # For unfrozen Llama, we use bfloat16 which doesn't need scaler
    scaler = GradScaler() if args.freeze_llama else None

    # Resume from checkpoint if provided
    start_epoch = 1
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=llama_device)

        # Load model weights
        if args.use_qformer and 'qformer_state_dict' in checkpoint:
            model.audio_encoder.qformer.load_state_dict(checkpoint['qformer_state_dict'])
            print("  Loaded Q-Former weights")
        elif 'projection_state_dict' in checkpoint:
            model.audio_encoder.projection.load_state_dict(checkpoint['projection_state_dict'])
            print("  Loaded projection weights")

        # Load Llama weights if available
        if 'llama_state_dict' in checkpoint:
            model.llama.load_state_dict(checkpoint['llama_state_dict'])
            print("  Loaded Llama weights")

        # Load optimizer state
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("  Loaded optimizer state")

        # Get starting epoch
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"  Resuming from epoch {start_epoch}")

    # Training loop
    print("\nStarting training...")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation steps: {args.gradient_accumulation_steps}")
    print(f"  Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Dropout: {args.dropout}")
    print(f"  Freeze Llama: {args.freeze_llama}")
    print(f"  Gradient checkpointing: {args.gradient_checkpointing}")
    print(f"  Using GradScaler: {scaler is not None}")
    print(f"  Num audio inputs: {args.num_audio}")
    print(f"  Deepfake only: {args.deepfake_only}")

    for epoch in range(start_epoch, args.num_epochs + 1):

        train_metrics = None

        train_metrics = train_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            epoch=epoch,
            device=llama_device,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            num_audio=args.num_audio,
        )
        # Print corrupted file statistics
        total_samples = len(train_dataset.data)
        corrupted = train_dataset.corrupted_count
        corrupted_pct = 100 * corrupted / total_samples if total_samples > 0 else 0
        print(f"Epoch {epoch}/{args.num_epochs} - Train Loss: {train_metrics['loss']:.4f} - Corrupted: {corrupted} ({corrupted_pct:.2f}%)")

        # Evaluate on validation set
        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                dataloader=val_loader,
                tokenizer=tokenizer,
                device=llama_device,
                num_audio=args.num_audio,
                deepfake_only=args.deepfake_only,
            )
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Acc: {val_metrics['acc']:.4f} | Real Acc: {val_metrics['real_acc']:.4f} ({val_metrics['real_total']}) | Fake Acc: {val_metrics['fake_acc']:.4f} ({val_metrics['fake_total']})")
            print(f"  Speaker Acc: {val_metrics['speaker_acc']:.4f} ({val_metrics['speaker_total']}) | Same Acc: {val_metrics['speaker_same_acc']:.4f} ({val_metrics['speaker_same_total']}) | Diff Acc: {val_metrics['speaker_diff_acc']:.4f} ({val_metrics['speaker_diff_total']})")

        # Save checkpoint
        if epoch % args.save_every == 0:
            checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch}.pt")
            save_dict = {
                'epoch': epoch,
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'args': vars(args),
            }
            # Save Q-Former or projection weights
            if args.use_qformer:
                save_dict['qformer_state_dict'] = model.audio_encoder.qformer.state_dict()
            else:
                save_dict['projection_state_dict'] = model.audio_encoder.projection.state_dict()
            # Save Llama weights if trainable
            if not args.freeze_llama:
                save_dict['llama_state_dict'] = model.llama.state_dict()
            if val_loader is not None:
                save_dict['val_metrics'] = val_metrics
            torch.save(save_dict, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    print("Training complete!")


if __name__ == "__main__":
    main()

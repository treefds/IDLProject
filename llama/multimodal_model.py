# Copyright (c) Meta Platforms, Inc. and affiliates.
# Multimodal Llama model for audio deepfake detection and speaker recognition

import torch
import torch.nn as nn
from typing import Optional
from llama.model import Transformer, ModelArgs
from llama.audio_encoder import AudioEncoder


class MultimodalLlama(nn.Module):
    """
    Multimodal Llama model that processes dual audio inputs for deepfake detection
    and speaker recognition tasks.
    """

    def __init__(
        self,
        llama_model: Transformer,
        whisper_model: str = "openai/whisper-medium",
        freeze_llama: bool = True,
        freeze_whisper: bool = True,
    ):
        """
        Initialize the MultimodalLlama model.

        Args:
            llama_model (Transformer): Pre-loaded Llama model
            whisper_model (str): Whisper model name/path
            freeze_llama (bool): Whether to freeze Llama parameters
            freeze_whisper (bool): Whether to freeze Whisper parameters
        """
        super().__init__()

        self.llama = llama_model
        self.llama_dim = llama_model.params.dim

        # Audio encoder (shared for both audio inputs)
        self.audio_encoder = AudioEncoder(
            whisper_model=whisper_model,
            llama_dim=self.llama_dim,
            freeze_whisper=freeze_whisper,
        )

        # Freeze Llama if requested
        if freeze_llama:
            print("Freezing Llama parameters")
            for param in self.llama.parameters():
                param.requires_grad = False

        self.freeze_llama = freeze_llama

        # Only the projection layer is trainable
        print(f"Trainable parameters: projection layer only")
        self._print_trainable_parameters()

    def _print_trainable_parameters(self):
        """Print the number of trainable parameters."""
        trainable_params = 0
        all_params = 0
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"  Trainable: {name} ({param.numel():,} params)")

        print(f"\nTotal parameters: {all_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / all_params:.2f}%")

    def forward(
        self,
        audio1_features: torch.Tensor,
        audio2_features: torch.Tensor,
        tokens: torch.Tensor,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """
        Forward pass through the multimodal model.

        Args:
            audio1_features (torch.Tensor): Authentic audio features [batch, 80, seq_len]
            audio2_features (torch.Tensor): Unknown audio features [batch, 80, seq_len]
            tokens (torch.Tensor): Text token indices [batch, seq_len]
            start_pos (int): Starting position for attention caching

        Returns:
            torch.Tensor: Output logits [batch, seq_len, vocab_size]
        """
        # Encode both audio inputs
        audio1_embeds = self.audio_encoder(audio1_features)  # [batch, audio_len1, dim]
        audio2_embeds = self.audio_encoder(audio2_features)  # [batch, audio_len2, dim]

        # Concatenate audio embeddings as prefix
        # [batch, audio_len1 + audio_len2, dim]
        audio_prefix = torch.cat([audio1_embeds, audio2_embeds], dim=1)

        # Forward through Llama with audio prefix
        logits = self.llama(tokens, start_pos, prefix_embeds=audio_prefix)

        return logits

    def generate(
        self,
        audio1_path: str,
        audio2_path: str,
        prompt_tokens: torch.Tensor,
        max_gen_len: int,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ):
        """
        Generate text given two audio inputs and a prompt.

        Args:
            audio1_path (str): Path to authentic audio file
            audio2_path (str): Path to unknown audio file
            prompt_tokens (torch.Tensor): Prompt token indices [1, prompt_len]
            max_gen_len (int): Maximum generation length
            temperature (float): Sampling temperature (0 for greedy)
            top_p (float): Nucleus sampling threshold

        Returns:
            torch.Tensor: Generated token sequence [1, total_len]
        """
        # Load and process audio files
        audio1_features = self.audio_encoder.encode_audio(audio1_path)
        audio2_features = self.audio_encoder.encode_audio(audio2_path)

        # Move to same device as model
        device = next(self.parameters()).device
        audio1_features = audio1_features.to(device)
        audio2_features = audio2_features.to(device)
        prompt_tokens = prompt_tokens.to(device)

        # Encode audio
        with torch.no_grad():
            audio1_embeds = self.audio_encoder(audio1_features)
            audio2_embeds = self.audio_encoder(audio2_features)
            audio_prefix = torch.cat([audio1_embeds, audio2_embeds], dim=1)

        # Generation loop
        generated = prompt_tokens.clone()

        for cur_pos in range(len(prompt_tokens[0]), len(prompt_tokens[0]) + max_gen_len):
            # Get logits for next token
            logits = self.llama(generated, start_pos=0, prefix_embeds=audio_prefix)
            next_token_logits = logits[:, -1, :]  # [batch, vocab_size]

            # Apply temperature
            if temperature > 0:
                next_token_logits = next_token_logits / temperature

                # Top-p sampling
                probs = torch.softmax(next_token_logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumsum_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                next_token_logits[sorted_indices_to_remove] = float('-inf')
                next_token = torch.multinomial(torch.softmax(next_token_logits, dim=-1), num_samples=1)
            else:
                # Greedy sampling
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Check for EOS token (assuming token id 2)
            if next_token.item() == 2:
                break

        return generated

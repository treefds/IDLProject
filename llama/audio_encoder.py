# Copyright (c) Meta Platforms, Inc. and affiliates.
# Audio encoder for multimodal Llama

import torch
import torch.nn as nn
from transformers import WavLMModel, AutoFeatureExtractor
from typing import Optional


class AudioEncoder(nn.Module):
    """
    Audio encoder that uses WavLM to extract audio features
    and projects them to Llama's embedding space.
    Optionally uses Q-Former for better audio-text alignment.
    """

    def __init__(
        self,
        wavlm_model: str = "microsoft/wavlm-base-plus",
        llama_dim: int = 4096,
        freeze_encoder: bool = True,
        max_audio_len: float = 5.0,  # seconds
        sampling_rate: int = 16000,
        use_qformer: bool = False,
        num_query_tokens: int = 32,
        qformer_layers: int = 6,
        dropout: float = 0.1,
    ):
        """
        Initialize the AudioEncoder.

        Args:
            wavlm_model (str): WavLM model name/path. Default: "microsoft/wavlm-base-plus"
            llama_dim (int): Llama embedding dimension. Default: 4096
            freeze_encoder (bool): Whether to freeze WavLM parameters. Default: True
            max_audio_len (float): Maximum audio length in seconds. Default: 5.0
            sampling_rate (int): Audio sampling rate. Default: 16000
            use_qformer (bool): Whether to use Q-Former. Default: False
            num_query_tokens (int): Number of Q-Former query tokens. Default: 32
            qformer_layers (int): Number of Q-Former layers. Default: 6
            dropout (float): Dropout rate for regularization. Default: 0.1
        """
        super().__init__()

        # Load WavLM model
        print(f"Loading WavLM model: {wavlm_model}")
        self.encoder = WavLMModel.from_pretrained(wavlm_model)
        self.processor = AutoFeatureExtractor.from_pretrained(wavlm_model)

        # Get WavLM dimension
        self.encoder_dim = self.encoder.config.hidden_size  # 768 for base
        self.llama_dim = llama_dim

        # Audio settings
        self.sampling_rate = sampling_rate
        self.max_audio_len = max_audio_len
        self.max_audio_samples = int(max_audio_len * sampling_rate)  # 5s * 16000 = 80000 samples

        # WavLM outputs ~50 tokens per second (320 samples per token)
        # 5 seconds -> ~249 tokens
        self.expected_seq_len = int(max_audio_len * 50)

        # Use Q-Former or simple projection
        self.use_qformer = use_qformer
        self.dropout = nn.Dropout(dropout)

        if use_qformer:
            from llama.qformer import QFormer
            self.qformer = QFormer(
                audio_dim=self.encoder_dim,
                hidden_size=768,
                output_dim=llama_dim,
                num_query_tokens=num_query_tokens,
                num_layers=qformer_layers,
                num_heads=12,
                ffn_dim=3072,
                dropout=dropout,
            )
            self.projection = None
            self.output_seq_len = num_query_tokens
            print(f"Using Q-Former with {num_query_tokens} query tokens, dropout={dropout}")
        else:
            self.qformer = None
            self.projection = nn.Linear(self.encoder_dim, llama_dim)
            self.output_seq_len = self.expected_seq_len
            print(f"Using simple linear projection, dropout={dropout}")

        # Freeze encoder if requested
        if freeze_encoder:
            print("Freezing WavLM parameters")
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

        self.freeze_encoder = freeze_encoder

        print(f"Audio config: {max_audio_len}s, {self.max_audio_samples} samples")
        print(f"Output sequence length: {self.output_seq_len} tokens")

    def forward(self, audio_input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the audio encoder.

        Args:
            audio_input (torch.Tensor): Raw audio waveform [batch, samples]

        Returns:
            torch.Tensor: Audio embeddings [batch, seq_len, llama_dim]
                         seq_len = num_query_tokens if use_qformer else ~249
        """
        # Encode audio with WavLM
        if self.freeze_encoder:
            with torch.no_grad():
                encoder_outputs = self.encoder(
                    audio_input,
                    return_dict=True
                )
        else:
            encoder_outputs = self.encoder(
                audio_input,
                return_dict=True
            )

        # Get last hidden state: [batch, audio_seq_len, encoder_dim]
        audio_embeds = encoder_outputs.last_hidden_state

        # Project to Llama space
        if self.use_qformer:
            # Q-Former: [batch, num_query_tokens, llama_dim]
            audio_embeds = self.qformer(audio_embeds)
        else:
            # Linear projection: [batch, audio_seq_len, llama_dim]
            audio_embeds = self.projection(audio_embeds)

        # Apply dropout for regularization
        audio_embeds = self.dropout(audio_embeds)

        return audio_embeds

    def load_audio(self, audio_path: str) -> torch.Tensor:
        """
        Load and preprocess an audio file to fixed length.

        Args:
            audio_path (str): Path to audio file

        Returns:
            torch.Tensor: Preprocessed audio [samples]
        """
        import soundfile as sf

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


# Keep backward compatibility with old name
def load_audio_fixed_length(audio_path: str, max_len_samples: int, sampling_rate: int = 16000) -> torch.Tensor:
    """
    Standalone function to load audio with fixed length.
    """
    import soundfile as sf
    import numpy as np

    # Load audio file
    audio, sr = sf.read(audio_path, dtype='float32')

    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample if necessary
    if sr != sampling_rate:
        import resampy
        audio = resampy.resample(audio, sr, sampling_rate)

    # Pad or truncate to fixed length
    if len(audio) > max_len_samples:
        audio = audio[:max_len_samples]
    elif len(audio) < max_len_samples:
        padding = max_len_samples - len(audio)
        audio = np.pad(audio, (0, padding), mode='constant', constant_values=0)

    return torch.from_numpy(audio)

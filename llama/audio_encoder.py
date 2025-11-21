# Copyright (c) Meta Platforms, Inc. and affiliates.
# Audio encoder for multimodal Llama

import torch
import torch.nn as nn
from transformers import WhisperModel, WhisperProcessor


class AudioEncoder(nn.Module):
    """
    Audio encoder that uses Whisper to extract audio features
    and projects them to Llama's embedding space.
    """

    def __init__(
        self,
        whisper_model: str = "openai/whisper-medium",
        llama_dim: int = 4096,
        freeze_whisper: bool = True,
    ):
        """
        Initialize the AudioEncoder.

        Args:
            whisper_model (str): Whisper model name/path. Default: "openai/whisper-medium"
            llama_dim (int): Llama embedding dimension. Default: 4096
            freeze_whisper (bool): Whether to freeze Whisper parameters. Default: True
        """
        super().__init__()

        # Load Whisper model
        print(f"Loading Whisper model: {whisper_model}")
        self.whisper = WhisperModel.from_pretrained(whisper_model)
        self.processor = WhisperProcessor.from_pretrained(whisper_model)

        # Get Whisper dimension
        self.whisper_dim = self.whisper.config.d_model  # 1024 for medium, 512 for base
        self.llama_dim = llama_dim

        # Simple linear projection (as requested)
        self.projection = nn.Linear(self.whisper_dim, llama_dim)

        # Freeze Whisper if requested
        if freeze_whisper:
            print("Freezing Whisper parameters")
            for param in self.whisper.parameters():
                param.requires_grad = False
            self.whisper.eval()

        self.freeze_whisper = freeze_whisper

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the audio encoder.

        Args:
            audio_features (torch.Tensor): Mel-spectrogram features [batch, 80, seq_len]
                                          or input_features from WhisperProcessor

        Returns:
            torch.Tensor: Projected audio embeddings [batch, audio_seq_len, llama_dim]
        """
        # Encode audio with Whisper
        if self.freeze_whisper:
            with torch.no_grad():
                encoder_outputs = self.whisper.encoder(
                    audio_features,
                    return_dict=True
                )
        else:
            encoder_outputs = self.whisper.encoder(
                audio_features,
                return_dict=True
            )

        # Get last hidden state: [batch, audio_seq_len, whisper_dim]
        audio_embeds = encoder_outputs.last_hidden_state

        # Project to Llama space: [batch, audio_seq_len, llama_dim]
        audio_embeds = self.projection(audio_embeds)

        return audio_embeds

    def encode_audio(self, audio_path: str, sampling_rate: int = 16000) -> torch.Tensor:
        """
        Load and encode an audio file.

        Args:
            audio_path (str): Path to audio file
            sampling_rate (int): Target sampling rate. Default: 16000

        Returns:
            torch.Tensor: Input features ready for forward pass
        """
        import soundfile as sf
        import numpy as np

        # Load audio file with soundfile (native FLAC support)
        audio, sr = sf.read(audio_path, dtype='float32')

        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        # Resample if necessary
        if sr != sampling_rate:
            import resampy
            audio = resampy.resample(audio, sr, sampling_rate)

        # Process with Whisper processor
        input_features = self.processor(
            audio,
            sampling_rate=sampling_rate,
            return_tensors="pt"
        ).input_features

        return input_features

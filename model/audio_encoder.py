"""
Audio Encoder Module.

This module provides support for different audio encoders including
WavLM, HuBERT, and Whisper for deepfake detection.
"""

import torch
import torch.nn as nn
from typing import Optional, Union
from enum import Enum


class AudioEncoderType(Enum):
    """Supported audio encoder types."""
    WAVLM = "wavlm"
    HUBERT = "hubert"
    WHISPER = "whisper"

__all__ = ['AudioEncoderType', 'AudioEncoder', 'create_audio_encoder']


class AudioEncoder(nn.Module):
    """
    Unified audio encoder interface supporting multiple pretrained models.
    
    WavLM-Base or HuBERT-Base at 16kHz sampling.
    """
    
    def __init__(self,
                 encoder_type: Union[AudioEncoderType, str] = AudioEncoderType.WAVLM,
                 model_name: Optional[str] = None,
                 freeze: bool = True,
                 device: str = "auto"):
        """
        Initialize the audio encoder.
        
        Args:
            encoder_type: Type of encoder (wavlm, hubert, whisper)
            model_name: Specific model name/checkpoint
            freeze: Whether to freeze encoder parameters
            device: Device to use for computation
        """
        super().__init__()
        
        if isinstance(encoder_type, str):
            encoder_type = AudioEncoderType(encoder_type.lower())
        
        self.encoder_type = encoder_type
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load appropriate encoder
        if encoder_type == AudioEncoderType.WAVLM:
            self.encoder = self._load_wavlm(model_name)
        elif encoder_type == AudioEncoderType.HUBERT:
            self.encoder = self._load_hubert(model_name)
        elif encoder_type == AudioEncoderType.WHISPER:
            self.encoder = self._load_whisper(model_name)
        else:
            raise ValueError(f"Unsupported encoder type: {encoder_type}")
        
        # Freeze if requested
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        self.encoder.to(self.device)
    
    def _load_wavlm(self, model_name: Optional[str] = None) -> nn.Module:
        """Load WavLM encoder."""
        model_name = model_name or "microsoft/wavlm-base"

        from transformers import Wav2Vec2FeatureExtractor, WavLMModel

        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        encoder = WavLMModel.from_pretrained(model_name)
        return encoder
    
    def _load_hubert(self, model_name: Optional[str] = None) -> nn.Module:
        """Load HuBERT encoder."""
        try:
            from transformers import HubertModel, Wav2Vec2Processor
            model_name = model_name or "facebook/hubert-base-ls960"
            self.processor = Wav2Vec2Processor.from_pretrained(model_name)
            encoder = HubertModel.from_pretrained(model_name)
            return encoder
        except ImportError:
            raise ImportError("transformers package required for HuBERT. Install with: pip install transformers")
    
    def _load_whisper(self, model_name: Optional[str] = None) -> nn.Module:
        """Load Whisper encoder."""
        try:
            from transformers import WhisperModel, WhisperProcessor
            model_name = model_name or "openai/whisper-small"
            self.processor = WhisperProcessor.from_pretrained(model_name)
            encoder = WhisperModel.from_pretrained(model_name)
            return encoder
        except ImportError:
            raise ImportError("transformers package required for Whisper. Install with: pip install transformers")
    
    def encode(self, audio: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        """
        Encode audio to embeddings.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Encoded embeddings of shape [B, T', D]
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        audio = audio.to(self.device)
        
        # Process based on encoder type
        if self.encoder_type == AudioEncoderType.WAVLM:
            return self._encode_wavlm(audio, sample_rate)
        elif self.encoder_type == AudioEncoderType.HUBERT:
            return self._encode_hubert(audio, sample_rate)
        elif self.encoder_type == AudioEncoderType.WHISPER:
            return self._encode_whisper(audio, sample_rate)
    
    def _encode_wavlm(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Encode with WavLM."""
        # TODO: review this function
        # Ensure audio is 1D or 2D (batch, samples) or (samples,)
        if audio.dim() > 2:
            # Squeeze extra dimensions
            audio = audio.squeeze()
        
        # Convert to numpy if needed (processor expects numpy arrays or lists)
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Ensure 1D or 2D
        if audio_np.ndim > 2:
            audio_np = audio_np.squeeze()
        
        # Process audio - processor expects 1D numpy array or list
        # Handle batch dimension: convert 2D array to list of 1D arrays
        if audio_np.ndim == 2:
            # Batch: convert to list of 1D arrays
            audio_list = [audio_np[i] for i in range(audio_np.shape[0])]
            inputs = self.processor(
                audio_list,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        else:
            # Single audio sample (1D)
            inputs = self.processor(
                audio_np,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encode
        with torch.no_grad() if not self.training else torch.enable_grad():
            outputs = self.encoder(**inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings
    
    def _encode_hubert(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Encode with HuBERT."""
        # Ensure audio is 1D or 2D (batch, samples) or (samples,)
        if audio.dim() > 2:
            # Squeeze extra dimensions
            audio = audio.squeeze()
        
        # Convert to numpy if needed
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Ensure 1D or 2D
        if audio_np.ndim > 2:
            audio_np = audio_np.squeeze()
        
        # Process audio - processor expects 1D numpy array or list
        if audio_np.ndim == 2:
            # Batch: convert to list of 1D arrays
            audio_list = [audio_np[i] for i in range(audio_np.shape[0])]
            inputs = self.processor(
                audio_list,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        else:
            # Single audio sample (1D)
            inputs = self.processor(
                audio_np,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encode
        with torch.no_grad() if not self.training else torch.enable_grad():
            outputs = self.encoder(**inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings
    
    def _encode_whisper(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Encode with Whisper."""
        # Ensure audio is 1D or 2D (batch, samples) or (samples,)
        if audio.dim() > 2:
            # Squeeze extra dimensions
            audio = audio.squeeze()
        
        # Convert to numpy if needed
        if isinstance(audio, torch.Tensor):
            audio_np = audio.cpu().numpy()
        else:
            audio_np = audio
        
        # Ensure 1D or 2D
        if audio_np.ndim > 2:
            audio_np = audio_np.squeeze()
        
        # Process audio - processor expects 1D numpy array or list
        if audio_np.ndim == 2:
            # Batch: convert to list of 1D arrays
            audio_list = [audio_np[i] for i in range(audio_np.shape[0])]
            inputs = self.processor(
                audio_list,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        else:
            # Single audio sample (1D)
            inputs = self.processor(
                audio_np,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Encode (Whisper needs decoder_input_ids)
        batch_size = inputs['input_features'].shape[0]
        decoder_input_ids = torch.tensor([[1, 1]] * batch_size) * self.encoder.config.decoder_start_token_id
        decoder_input_ids = decoder_input_ids.to(self.device)
        
        with torch.no_grad() if not self.training else torch.enable_grad():
            outputs = self.encoder(decoder_input_ids=decoder_input_ids, **inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings
    
    def forward(self, audio: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        """Forward pass."""
        return self.encode(audio, sample_rate)
    
    def pool(self, embeddings: torch.Tensor, method: str = "mean") -> torch.Tensor:
        """
        Pool embeddings across time dimension.
        
        Args:
            embeddings: Embeddings of shape [B, T', D]
            method: Pooling method ("mean", "max", "first", "last")
            
        Returns:
            Pooled embeddings of shape [B, D]
        """
        if method == "mean":
            return embeddings.mean(dim=1)
        elif method == "max":
            return embeddings.max(dim=1)[0]
        elif method == "first":
            return embeddings[:, 0, :]
        elif method == "last":
            return embeddings[:, -1, :]
        else:
            raise ValueError(f"Unknown pooling method: {method}")


def create_audio_encoder(encoder_type: str = "wavlm",
                         model_name: Optional[str] = None,
                         freeze: bool = True,
                         device: str = "auto") -> AudioEncoder:
    """
    Factory function to create an audio encoder.
    
    Args:
        encoder_type: Type of encoder (wavlm, hubert, whisper)
        model_name: Specific model name/checkpoint
        freeze: Whether to freeze encoder parameters
        device: Device to use for computation
        
    Returns:
        AudioEncoder instance
    """
    return AudioEncoder(
        encoder_type=encoder_type,
        model_name=model_name,
        freeze=freeze,
        device=device
    )


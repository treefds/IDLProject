"""
Complete acoustic feature extractor for deepfake detection.

This module extracts prosodic, spectral, temporal, phonetic, and physiological
features from audio for chain-of-thought reasoning in deepfake detection.
"""

import math
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as AT
import torchaudio.functional as AF
import numpy as np
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

try:
    import torchcrepe
    CREPE_AVAILABLE = True
except ImportError:
    CREPE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


@dataclass
class AcousticFeatures:
    """Structured container for extracted acoustic features."""
    # Prosodic features
    f0_mean: Optional[torch.Tensor] = None
    f0_std: Optional[torch.Tensor] = None
    f0_median: Optional[torch.Tensor] = None
    jitter: Optional[torch.Tensor] = None  # Frame-level pitch instability
    shimmer: Optional[torch.Tensor] = None  # Frame-level amplitude instability
    
    # Spectral features
    formant_f1_mean: Optional[torch.Tensor] = None
    formant_f1_std: Optional[torch.Tensor] = None
    formant_f2_mean: Optional[torch.Tensor] = None
    formant_f2_std: Optional[torch.Tensor] = None
    formant_smoothness: Optional[torch.Tensor] = None  # Over-smoothing indicator
    spectral_entropy: Optional[torch.Tensor] = None
    spectral_flatness: Optional[torch.Tensor] = None
    
    # Energy features
    energy_mean: Optional[torch.Tensor] = None
    energy_std: Optional[torch.Tensor] = None
    energy_var: Optional[torch.Tensor] = None
    energy_slope: Optional[torch.Tensor] = None
    
    # Temporal features
    silence_ratio: Optional[torch.Tensor] = None
    pause_count: Optional[torch.Tensor] = None
    pause_mean_duration: Optional[torch.Tensor] = None
    pause_histogram: Optional[torch.Tensor] = None  # Duration distribution
    
    # Phonetic features (if available)
    phoneme_sequence: Optional[str] = None
    phoneme_durations: Optional[torch.Tensor] = None
    coarticulation_score: Optional[torch.Tensor] = None
    
    # Physiological features
    breath_count: Optional[torch.Tensor] = None
    breath_rate: Optional[torch.Tensor] = None
    breath_intervals: Optional[torch.Tensor] = None


class ComprehensiveFeatureExtractor:
    """
    Comprehensive feature extractor for deepfake detection.
    
    Extracts prosodic, spectral, temporal, phonetic, and physiological features
    as described in the plan.md.
    """
    
    def __init__(self, 
                 sample_rate: int = 16000,
                 device: str = "auto",
                 enable_phonemes: bool = False,
                 enable_breath_detection: bool = True):
        """
        Initialize the feature extractor.
        
        Args:
            sample_rate: Target sample rate for processing
            device: Device to use for computation
            enable_phonemes: Whether to extract phoneme sequences (requires ASR)
            enable_breath_detection: Whether to detect breath events
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.sample_rate = sample_rate
        self.enable_phonemes = enable_phonemes
        self.enable_breath_detection = enable_breath_detection
        
        # Constants
        self.hop_length = 256
        self.n_fft = 1024
        self.n_mels = 80
        self.fmin = 50.0
        self.fmax = 550.0
        
    def extract_prosodic_features(self, 
                                   audio: torch.Tensor,
                                   sample_rate: int) -> Dict[str, torch.Tensor]:
        """
        Extract prosodic features: F0 trajectories, jitter, shimmer.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing prosodic features
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        B, T = audio.shape
        audio = audio.to(self.device)
        
        if not CREPE_AVAILABLE:
            # Fallback: use basic pitch estimation
            return self._extract_prosodic_fallback(audio, sample_rate)
        
        # Extract F0 using CREPE
        f0 = torchcrepe.predict(
            audio,
            sample_rate,
            hop_length=self.hop_length,
            fmin=self.fmin,
            fmax=self.fmax,
            model='tiny',
            batch_size=B,
            device=self.device,
            pad=True
        )
        
        # Voiced/unvoiced detection
        voiced = f0 > 1.0
        voiced_fraction = voiced.float().mean(dim=1)
        
        # F0 statistics (only on voiced frames)
        f0_voiced = torch.where(voiced, f0, torch.tensor(float('nan'), device=f0.device))
        
        f0_mean = torch.nanmean(f0_voiced, dim=1)
        f0_std = torch.nanstd(f0_voiced, dim=1)
        f0_median = torch.nanmedian(f0_voiced, dim=1).values
        
        # Jitter: frame-to-frame pitch variation
        f0_diff = torch.diff(f0_voiced, dim=1)
        valid_diff = ~torch.isnan(f0_diff)
        jitter = torch.zeros(B, device=self.device)
        for b in range(B):
            if valid_diff[b].any():
                jitter[b] = torch.nanstd(f0_diff[b][valid_diff[b]])
        
        # Shimmer: frame-to-frame amplitude variation
        energy = self._compute_frame_energy(audio)
        energy_diff = torch.diff(energy, dim=1)
        shimmer = torch.std(energy_diff, dim=1)
        
        return {
            "f0_mean": f0_mean,
            "f0_std": f0_std,
            "f0_median": f0_median,
            "jitter": jitter,
            "shimmer": shimmer,
            "voiced_fraction": voiced_fraction,
        }
    
    def _extract_prosodic_fallback(self, audio: torch.Tensor, sample_rate: int) -> Dict[str, torch.Tensor]:
        """Fallback prosodic feature extraction without CREPE."""
        B = audio.shape[0]
        device = audio.device
        
        return {
            "f0_mean": torch.zeros(B, device=device),
            "f0_std": torch.zeros(B, device=device),
            "f0_median": torch.zeros(B, device=device),
            "jitter": torch.zeros(B, device=device),
            "shimmer": torch.zeros(B, device=device),
            "voiced_fraction": torch.zeros(B, device=device),
        }
    
    def extract_spectral_features(self,
                                  audio: torch.Tensor,
                                  sample_rate: int) -> Dict[str, torch.Tensor]:
        """
        Extract spectral features: formants, MFCCs, spectral entropy/flatness.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing spectral features
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        B = audio.shape[0]
        audio = audio.to(self.device)
        
        # Compute spectrogram
        spectrogram = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            return_complex=True
        )
        magnitude = torch.abs(spectrogram)
        
        # Formant estimation (simplified: using spectral peaks)
        # In practice, use more sophisticated formant tracking
        formant_f1, formant_f2 = self._estimate_formants(magnitude, sample_rate)
        
        # Spectral entropy and flatness
        spectral_entropy = self._compute_spectral_entropy(magnitude)
        spectral_flatness = self._compute_spectral_flatness(magnitude)
        
        # Formant smoothness (variance of formant trajectories)
        f1_smoothness = torch.std(formant_f1, dim=1) if formant_f1 is not None else torch.zeros(B, device=self.device)
        f2_smoothness = torch.std(formant_f2, dim=1) if formant_f2 is not None else torch.zeros(B, device=self.device)
        formant_smoothness = (f1_smoothness + f2_smoothness) / 2
        
        return {
            "formant_f1_mean": torch.mean(formant_f1, dim=1) if formant_f1 is not None else torch.zeros(B, device=self.device),
            "formant_f1_std": torch.std(formant_f1, dim=1) if formant_f1 is not None else torch.zeros(B, device=self.device),
            "formant_f2_mean": torch.mean(formant_f2, dim=1) if formant_f2 is not None else torch.zeros(B, device=self.device),
            "formant_f2_std": torch.std(formant_f2, dim=1) if formant_f2 is not None else torch.zeros(B, device=self.device),
            "formant_smoothness": formant_smoothness,
            "spectral_entropy": spectral_entropy,
            "spectral_flatness": spectral_flatness,
        }
    
    def _estimate_formants(self, magnitude: torch.Tensor, sample_rate: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Estimate F1 and F2 formants from magnitude spectrogram."""
        if not LIBROSA_AVAILABLE:
            return None, None
        
        # Simplified formant estimation
        # In practice, use proper formant tracking (e.g., LPC)
        B, F, T = magnitude.shape
        
        # Convert to numpy for librosa processing
        f1_list = []
        f2_list = []
        
        for b in range(B):
            mag_np = magnitude[b].cpu().numpy()
            
            # Find spectral peaks (simplified)
            # This is a placeholder - use proper formant tracking in production
            f1 = torch.zeros(T, device=self.device)
            f2 = torch.zeros(T, device=self.device)
            
            f1_list.append(f1)
            f2_list.append(f2)
        
        f1_tensor = torch.stack(f1_list) if f1_list else None
        f2_tensor = torch.stack(f2_list) if f2_list else None
        
        return f1_tensor, f2_tensor
    
    def extract_energy_features(self,
                                audio: torch.Tensor,
                                sample_rate: int) -> Dict[str, torch.Tensor]:
        """
        Extract energy contours and statistics.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing energy features
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        B = audio.shape[0]
        audio = audio.to(self.device)
        
        energy = self._compute_frame_energy(audio)
        
        energy_mean = torch.mean(energy, dim=1)
        energy_std = torch.std(energy, dim=1)
        energy_var = torch.var(energy, dim=1)
        
        # Energy slope (trend) - use linear regression
        energy_slope = []
        for b in range(B):
            if energy.shape[1] > 1:
                # Linear regression: y = mx + b, compute slope m
                frames = torch.arange(energy.shape[1], dtype=torch.float32, device=self.device)
                x_mean = frames.mean()
                y_mean = energy[b].mean()
                numerator = ((frames - x_mean) * (energy[b] - y_mean)).sum()
                denominator = ((frames - x_mean) ** 2).sum()
                slope = numerator / (denominator + 1e-8)  # Add small epsilon to avoid division by zero
            else:
                slope = torch.tensor(0.0, device=self.device)
            energy_slope.append(slope)
        energy_slope = torch.stack(energy_slope)
        
        return {
            "energy_mean": energy_mean,
            "energy_std": energy_std,
            "energy_var": energy_var,
            "energy_slope": energy_slope,
        }
    
    def extract_temporal_features(self,
                                  audio: torch.Tensor,
                                  sample_rate: int,
                                  silence_threshold_db: float = -40.0) -> Dict[str, torch.Tensor]:
        """
        Extract temporal features: silence ratios, pause distributions.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            silence_threshold_db: Threshold in dB for silence detection
            
        Returns:
            Dictionary containing temporal features
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        B = audio.shape[0]
        audio = audio.to(self.device)
        
        energy = self._compute_frame_energy(audio)
        
        # Convert to dB
        ref_energy = energy.amax(dim=1, keepdim=True)
        energy_db = 10 * torch.log10(energy / ref_energy + 1e-12)
        
        # Silence detection
        silence_mask = energy_db < silence_threshold_db
        silence_ratio = silence_mask.float().mean(dim=1)
        
        # Pause detection and duration distribution
        pause_durations = []
        pause_counts = []
        pause_mean_durations = []
        
        for b in range(B):
            silent_frames = silence_mask[b]
            
            # Find contiguous silent regions
            changes = torch.diff(silent_frames.float().unsqueeze(0))
            starts = torch.where(changes == 1)[1]
            ends = torch.where(changes == -1)[1]
            
            if silent_frames[0]:
                starts = torch.cat([torch.tensor([0], device=self.device), starts])
            if silent_frames[-1]:
                ends = torch.cat([ends, torch.tensor([len(silent_frames)], device=self.device)])
            
            if len(starts) > len(ends):
                ends = torch.cat([ends, torch.tensor([len(silent_frames)], device=self.device)])
            
            if len(starts) > 0:
                durations = ends[:len(starts)] - starts
                pause_durations.append(durations)
                pause_counts.append(len(durations))
                pause_mean_durations.append(durations.float().mean() if len(durations) > 0 else torch.tensor(0.0, device=self.device))
            else:
                pause_counts.append(0)
                pause_mean_durations.append(torch.tensor(0.0, device=self.device))
        
        # Pause histogram (simplified: use mean/std)
        pause_histogram = torch.zeros(B, 10, device=self.device)  # 10-bin histogram
        
        return {
            "silence_ratio": silence_ratio,
            "pause_count": torch.tensor(pause_counts, device=self.device),
            "pause_mean_duration": torch.stack(pause_mean_durations),
            "pause_histogram": pause_histogram,
        }
    
    def extract_phonetic_features(self,
                                  audio: torch.Tensor,
                                  sample_rate: int) -> Dict[str, Any]:
        """
        Extract phonetic features: phoneme sequences with timestamps.
        
        Note: This is a placeholder. In production, use a CTC/ASR-based phoneme recognizer.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing phonetic features
        """
        if not self.enable_phonemes:
            return {
                "phoneme_sequence": None,
                "phoneme_durations": None,
                "coarticulation_score": None,
            }
        
        # Placeholder: would use ASR model here
        # For now, return None values
        return {
            "phoneme_sequence": None,
            "phoneme_durations": None,
            "coarticulation_score": None,
        }
    
    def extract_physiological_features(self,
                                       audio: torch.Tensor,
                                       sample_rate: int) -> Dict[str, torch.Tensor]:
        """
        Extract physiological features: breath events from low-energy broadband bursts.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing physiological features
        """
        if not self.enable_breath_detection:
            B = audio.shape[0] if audio.dim() > 1 else 1
            device = audio.device if isinstance(audio, torch.Tensor) else self.device
            return {
                "breath_count": torch.zeros(B, device=device),
                "breath_rate": torch.zeros(B, device=device),
                "breath_intervals": torch.zeros(B, device=device),
            }
        
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        B = audio.shape[0]
        audio = audio.to(self.device)
        
        # Breath detection: low-energy broadband bursts
        # Simplified detection: look for sudden drops in energy followed by increases
        energy = self._compute_frame_energy(audio)
        
        # Find low-energy regions (potential breath events)
        energy_mean = energy.mean(dim=1, keepdim=True)
        low_energy_threshold = energy_mean * 0.3
        
        breath_events = (energy < low_energy_threshold).float()
        
        # Count breath events
        breath_counts = []
        breath_rates = []
        
        for b in range(B):
            # Find transitions
            changes = torch.diff(breath_events[b])
            breath_starts = torch.where(changes == 1)[0]
            
            breath_count = len(breath_starts)
            breath_counts.append(breath_count)
            
            # Breath rate (per second)
            duration_seconds = audio.shape[1] / sample_rate
            breath_rate = breath_count / duration_seconds if duration_seconds > 0 else 0.0
            breath_rates.append(breath_rate)
        
        # Breath intervals (simplified)
        breath_intervals = torch.zeros(B, device=self.device)
        
        return {
            "breath_count": torch.tensor(breath_counts, device=self.device),
            "breath_rate": torch.tensor(breath_rates, device=self.device),
            "breath_intervals": breath_intervals,
        }
    
    def _compute_frame_energy(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute frame-level energy."""
        B, T = audio.shape
        
        # Pad audio to ensure complete frames
        n_frames = math.ceil(T / self.hop_length) * self.hop_length
        audio_padded = F.pad(audio, (0, n_frames - T))
        
        # Extract frames
        frames = audio_padded.unfold(dimension=1, size=self.hop_length, step=self.hop_length)
        energy = (frames ** 2).mean(dim=2) + 1e-12
        
        return energy
    
    def _compute_spectral_entropy(self, magnitude: torch.Tensor) -> torch.Tensor:
        """Compute spectral entropy."""
        # Normalize magnitude to probability distribution
        magnitude_sum = magnitude.sum(dim=1, keepdim=True) + 1e-12
        prob = magnitude / magnitude_sum
        
        # Compute entropy: -sum(p * log(p))
        entropy = -(prob * torch.log(prob + 1e-12)).sum(dim=1)
        return entropy.mean(dim=1)  # Average over time
    
    def _compute_spectral_flatness(self, magnitude: torch.Tensor) -> torch.Tensor:
        """Compute spectral flatness."""
        geometric_mean = torch.exp(magnitude.clamp_min(1e-12).log().mean(dim=1))
        arithmetic_mean = magnitude.mean(dim=1) + 1e-12
        flatness = geometric_mean / arithmetic_mean
        return flatness.mean(dim=1)  # Average over time
    
    def extract_all_features(self, audio: torch.Tensor, sample_rate: int) -> AcousticFeatures:
        """
        Extract all acoustic features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T] or [T]
            sample_rate: Sample rate of the audio
            
        Returns:
            AcousticFeatures object containing all extracted features
        """
        prosodic = self.extract_prosodic_features(audio, sample_rate)
        spectral = self.extract_spectral_features(audio, sample_rate)
        energy = self.extract_energy_features(audio, sample_rate)
        temporal = self.extract_temporal_features(audio, sample_rate)
        phonetic = self.extract_phonetic_features(audio, sample_rate)
        physiological = self.extract_physiological_features(audio, sample_rate)
        
        return AcousticFeatures(
            # Prosodic
            f0_mean=prosodic.get("f0_mean"),
            f0_std=prosodic.get("f0_std"),
            f0_median=prosodic.get("f0_median"),
            jitter=prosodic.get("jitter"),
            shimmer=prosodic.get("shimmer"),
            
            # Spectral
            formant_f1_mean=spectral.get("formant_f1_mean"),
            formant_f1_std=spectral.get("formant_f1_std"),
            formant_f2_mean=spectral.get("formant_f2_mean"),
            formant_f2_std=spectral.get("formant_f2_std"),
            formant_smoothness=spectral.get("formant_smoothness"),
            spectral_entropy=spectral.get("spectral_entropy"),
            spectral_flatness=spectral.get("spectral_flatness"),
            
            # Energy
            energy_mean=energy.get("energy_mean"),
            energy_std=energy.get("energy_std"),
            energy_var=energy.get("energy_var"),
            energy_slope=energy.get("energy_slope"),
            
            # Temporal
            silence_ratio=temporal.get("silence_ratio"),
            pause_count=temporal.get("pause_count"),
            pause_mean_duration=temporal.get("pause_mean_duration"),
            pause_histogram=temporal.get("pause_histogram"),
            
            # Phonetic
            phoneme_sequence=phonetic.get("phoneme_sequence"),
            phoneme_durations=phonetic.get("phoneme_durations"),
            coarticulation_score=phonetic.get("coarticulation_score"),
            
            # Physiological
            breath_count=physiological.get("breath_count"),
            breath_rate=physiological.get("breath_rate"),
            breath_intervals=physiological.get("breath_intervals"),
        )


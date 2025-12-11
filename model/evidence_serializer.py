"""
Evidence Serialization Module.

This module serializes extracted acoustic features into structured text prompts for chain-of-thought reasoning in the LLM.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass

from model.feature_extractor import AcousticFeatures
from model.logger import get_logger


@dataclass
class SerializedEvidence:
    """Structured evidence representation."""
    text_prompt: str
    feature_vector: torch.Tensor  # Normalized feature vector for reconstruction
    feature_names: List[str]  # Names of features in order
    feature_weights: Optional[torch.Tensor] = None  # Weights for weighted reconstruction


class EvidenceSerializer:
    """
    Serializes acoustic features into structured text prompts for LLM reasoning.
    
    Features are normalized via z-score normalization
    and serialized into a textual format that the model can read and reason about.
    """
    
    def __init__(self, 
                 normalize: bool = True,
                 format_type: str = "structured"):
        """
        Initialize the evidence serializer.
        
        Args:
            normalize: Whether to normalize features via z-score normalization
            format_type: Format type ("structured" or "concise")
        """
        self.normalize = normalize
        self.format_type = format_type
        
        # Feature statistics for normalization (computed from training data)
        self.feature_mean: Optional[torch.Tensor] = None
        self.feature_std: Optional[torch.Tensor] = None
        self.feature_names: List[str] = []
    
    def fit(self, features_list: List[AcousticFeatures]) -> None:
        """
        Fit normalization statistics from a list of features.
        
        Args:
            features_list: List of AcousticFeatures objects from training data
        """
        if not self.normalize:
            return
        
        # Extract all features into a tensor
        feature_vectors = []
        feature_names = []
        
        for feat in features_list:
            vec, names = self._features_to_vector(feat)
            feature_vectors.append(vec)
            if not feature_names:
                feature_names = names
        
        # Stack into tensor
        feature_tensor = torch.stack(feature_vectors)  # [N, D]
        
        # Compute statistics
        self.feature_mean = feature_tensor.mean(dim=0)
        self.feature_std = feature_tensor.std(dim=0) + 1e-8  # Avoid division by zero
        self.feature_names = feature_names
    
    def _features_to_vector(self, features: AcousticFeatures) -> Tuple[torch.Tensor, List[str]]:
        """
        Convert AcousticFeatures to a vector representation.
        
        Args:
            features: AcousticFeatures object
            
        Returns:
            Tuple of (feature_vector, feature_names)
        """
        vector_parts = []
        feature_names = []
        
        # Prosodic features
        if features.f0_mean is not None:
            vector_parts.append(features.f0_mean)
            feature_names.append("f0_mean")
        if features.f0_std is not None:
            vector_parts.append(features.f0_std)
            feature_names.append("f0_std")
        if features.jitter is not None:
            vector_parts.append(features.jitter)
            feature_names.append("jitter")
        if features.shimmer is not None:
            vector_parts.append(features.shimmer)
            feature_names.append("shimmer")
        
        # Spectral features
        if features.formant_f1_mean is not None:
            vector_parts.append(features.formant_f1_mean)
            feature_names.append("formant_f1_mean")
        if features.formant_f2_mean is not None:
            vector_parts.append(features.formant_f2_mean)
            feature_names.append("formant_f2_mean")
        if features.formant_smoothness is not None:
            vector_parts.append(features.formant_smoothness)
            feature_names.append("formant_smoothness")
        if features.spectral_entropy is not None:
            vector_parts.append(features.spectral_entropy)
            feature_names.append("spectral_entropy")
        if features.spectral_flatness is not None:
            vector_parts.append(features.spectral_flatness)
            feature_names.append("spectral_flatness")
        
        # Energy features
        if features.energy_mean is not None:
            vector_parts.append(features.energy_mean)
            feature_names.append("energy_mean")
        if features.energy_std is not None:
            vector_parts.append(features.energy_std)
            feature_names.append("energy_std")
        if features.energy_var is not None:
            vector_parts.append(features.energy_var)
            feature_names.append("energy_var")
        
        # Temporal features
        if features.silence_ratio is not None:
            vector_parts.append(features.silence_ratio)
            feature_names.append("silence_ratio")
        if features.pause_count is not None:
            vector_parts.append(features.pause_count.float())
            feature_names.append("pause_count")
        if features.pause_mean_duration is not None:
            vector_parts.append(features.pause_mean_duration)
            feature_names.append("pause_mean_duration")
        
        # Physiological features
        if features.breath_count is not None:
            vector_parts.append(features.breath_count.float())
            feature_names.append("breath_count")
        if features.breath_rate is not None:
            vector_parts.append(features.breath_rate)
            feature_names.append("breath_rate")
        
        if not vector_parts:
            return torch.zeros(1), []
        
        feature_vector = torch.cat([v.flatten() for v in vector_parts])
        return feature_vector, feature_names
    
    def _normalize_features(self, feature_vector: torch.Tensor) -> torch.Tensor:
        """
        Normalize features via z-score normalization.
        
        Args:
            feature_vector: Raw feature vector
            
        Returns:
            Normalized feature vector
        """
        if not self.normalize or self.feature_mean is None:
            return feature_vector
        
        # Ensure compatible dimensions
        if feature_vector.shape[0] != self.feature_mean.shape[0]:
            # Handle batch dimension
            if feature_vector.dim() == 1:
                feature_vector = feature_vector.unsqueeze(0)
            
            # Pad or truncate to match
            D = self.feature_mean.shape[0]
            if feature_vector.shape[-1] < D:
                padding = torch.zeros(*feature_vector.shape[:-1], D - feature_vector.shape[-1],
                                     device=feature_vector.device, dtype=feature_vector.dtype)
                feature_vector = torch.cat([feature_vector, padding], dim=-1)
            elif feature_vector.shape[-1] > D:
                feature_vector = feature_vector[..., :D]
        
        normalized = (feature_vector - self.feature_mean) / self.feature_std
        return normalized
    
    def serialize(self, 
                  features_s1: AcousticFeatures,
                  features_s2: AcousticFeatures,
                  label: Optional[str] = None,
                  batch_idx: int = 0) -> SerializedEvidence:
        """
        Serialize acoustic features from two speakers into structured text prompt.
        
        Args:
            features_s1: Features from speaker 1 (reference)
            features_s2: Features from speaker 2 (to be classified)
            label: Optional ground truth label ("authentic" or "deepfake")
            batch_idx: Index in batch for text serialization (default: 0)
            
        Returns:
            SerializedEvidence object containing text prompt and feature vector
        """
        # Convert to vectors
        vec_s1, names_s1 = self._features_to_vector(features_s1)
        vec_s2, names_s2 = self._features_to_vector(features_s2)
        
        # Compute differences (as per plan.md: comparison between two speakers)
        # Use S2 features and differences from S1
        vec_diff = vec_s2 - vec_s1 if vec_s1.shape == vec_s2.shape else vec_s2
        
        # Normalize
        vec_s2_normalized = self._normalize_features(vec_s2)
        
        # Serialize to text (for batch, use first item or specified batch_idx)
        text_prompt = self._serialize_to_text(features_s1, features_s2, label, batch_idx)
        
        # Feature names
        feature_names = names_s2 if names_s2 else names_s1
        
        # Log evidence serialization
        logger = get_logger()
        if logger:
            logger.log_evidence_serialization(
                evidence=None,  # Will be set after creation
                feature_names=feature_names
            )
        
        evidence_obj = SerializedEvidence(
            text_prompt=text_prompt,
            feature_vector=vec_s2_normalized,
            feature_names=feature_names,
        )
        
        # Log prompt if enabled
        if logger and logger._log_prompts:
            logger.log_prompt(
                prompt=text_prompt,
                prompt_type="evidence_serialization",
                metadata={
                    "num_features": len(feature_names),
                    "label": label
                }
            )
        
        return evidence_obj
    
    def _serialize_to_text(self,
                           features_s1: AcousticFeatures,
                           features_s2: AcousticFeatures,
                           label: Optional[str] = None,
                           batch_idx: int = 0) -> str:
        """
        Serialize features to structured text format.
        
        The prompt format should be:
        - Structured representation with feature names and values
        - Comparison between two speakers
        - Format-constrained to elicit binary judgment
        
        Args:
            features_s1: Features from speaker 1
            features_s2: Features from speaker 2
            label: Optional ground truth label
            batch_idx: Index in batch to extract values from (default: 0)
            
        Returns:
            Structured text prompt
        """
        def _extract_value(tensor, idx=0):
            """Extract scalar value from tensor, handling batch dimension."""
            if tensor is None:
                return None
            if isinstance(tensor, torch.Tensor):
                if tensor.numel() > 1:
                    # Batch tensor, extract item at idx
                    return tensor[idx].item() if tensor.dim() > 0 else tensor.item()
                else:
                    # Single value tensor
                    return tensor.item()
            else:
                # Already a scalar or list
                if isinstance(tensor, (list, tuple)) and len(tensor) > idx:
                    return tensor[idx]
                return tensor
        
        parts = []
        
        # Add comparison header
        parts.append("Comparing two speech utterances:")
        parts.append("")
        
        # Prosodic features
        if features_s2.f0_mean is not None or features_s1.f0_mean is not None:
            parts.append("Prosodic Features:")
            if features_s2.f0_mean is not None:
                f0_s2 = _extract_value(features_s2.f0_mean, batch_idx)
                f0_s1 = _extract_value(features_s1.f0_mean, batch_idx) if features_s1.f0_mean is not None else 0
                f0_diff = f0_s2 - f0_s1
                parts.append(f"  F0 mean diff: {f0_diff:.2f} Hz")
            if features_s2.jitter is not None:
                jitter_val = _extract_value(features_s2.jitter, batch_idx)
                parts.append(f"  Jitter: {jitter_val:.4f}")
            if features_s2.shimmer is not None:
                shimmer_val = _extract_value(features_s2.shimmer, batch_idx)
                parts.append(f"  Shimmer: {shimmer_val:.4f}")
            parts.append("")
        
        # Spectral features
        if features_s2.formant_f1_mean is not None or features_s2.formant_f2_mean is not None:
            parts.append("Spectral Features:")
            if features_s2.formant_f1_mean is not None:
                f1_val = _extract_value(features_s2.formant_f1_mean, batch_idx)
                parts.append(f"  F1 mean: {f1_val:.2f} Hz")
            if features_s2.formant_f2_mean is not None:
                f2_val = _extract_value(features_s2.formant_f2_mean, batch_idx)
                parts.append(f"  F2 mean: {f2_val:.2f} Hz")
            if features_s2.formant_smoothness is not None:
                smooth_val = _extract_value(features_s2.formant_smoothness, batch_idx)
                parts.append(f"  F1/F2 smoothness: {smooth_val:.4f}")
            parts.append("")
        
        # Energy features
        if features_s2.energy_mean is not None or features_s2.energy_var is not None:
            parts.append("Energy Features:")
            if features_s2.energy_var is not None:
                energy_var_val = _extract_value(features_s2.energy_var, batch_idx)
                parts.append(f"  Energy variance: {energy_var_val:.4f}")
            parts.append("")
        
        # Temporal features
        if features_s2.silence_ratio is not None or features_s2.pause_count is not None:
            parts.append("Temporal Features:")
            if features_s2.pause_mean_duration is not None:
                pause_dur_val = _extract_value(features_s2.pause_mean_duration, batch_idx)
                parts.append(f"  Pause mean duration: {pause_dur_val:.4f}")
            if features_s2.pause_count is not None:
                pause_count_val = _extract_value(features_s2.pause_count, batch_idx)
                parts.append(f"  Pause count: {pause_count_val:.0f}")
            parts.append("")
        
        # Physiological features
        if features_s2.breath_rate is not None:
            parts.append("Physiological Features:")
            breath_rate_val = _extract_value(features_s2.breath_rate, batch_idx)
            parts.append(f"  Breath rate: {breath_rate_val:.2f} per second")
            parts.append("")
        
        # Instruction
        parts.append("Based on these acoustic features, determine if the second utterance is:")
        parts.append("- authentic (genuine human speech)")
        parts.append("- deepfake (synthetic or impersonated speech)")
        parts.append("")
        parts.append("First, reason about the evidence above, then provide your verdict.")
        
        if label:
            parts.append(f"[Ground truth: {label}]")
        
        return "\n".join(parts)
    
    def serialize_pair(self,
                      features_s1: AcousticFeatures,
                      features_s2: AcousticFeatures,
                      label: Optional[str] = None) -> SerializedEvidence:
        """
        Serialize a pair of features (alias for serialize).
        
        Args:
            features_s1: Features from speaker 1
            features_s2: Features from speaker 2
            label: Optional ground truth label
            
        Returns:
            SerializedEvidence object
        """
        return self.serialize(features_s1, features_s2, label)


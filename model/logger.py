"""
Logger module for CoT Deepfake Detection Model.

This module provides logging functionality for tracking prompts, features,
reasoning processes, and other important information during model execution.
"""

import logging
import os
from datetime import datetime
from typing import Optional, Dict, Any, List
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None


class ModelLogger:
    """
    Logger for CoT Deepfake Detection Model.
    
    Provides structured logging for:
    - Prompts (inference and training)
    - Feature extraction
    - Evidence serialization
    - CoT reasoning
    - Model outputs
    """
    
    def __init__(self,
                 log_dir: Optional[str] = None,
                 log_file: Optional[str] = None,
                 log_level: str = "INFO",
                 log_to_console: bool = True,
                 log_to_file: bool = True,
                 log_prompts: bool = True,
                 log_features: bool = False,
                 log_reasoning: bool = True):
        """
        Initialize the logger.
        
        Args:
            log_dir: Directory for log files (default: ./logs)
            log_file: Specific log file name (default: auto-generated with timestamp)
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
            log_to_console: Whether to log to console
            log_to_file: Whether to log to file
            log_prompts: Whether to log prompts (can be verbose)
            log_features: Whether to log feature extraction details
            log_reasoning: Whether to log reasoning outputs
        """
        self._log_prompts = log_prompts
        self._log_features = log_features
        self._log_reasoning = log_reasoning
        
        # Setup log directory
        if log_dir is None:
            log_dir = "./logs"
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup log file
        if log_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = f"cot_model_{timestamp}.log"
        self.log_file = self.log_dir / log_file
        
        # Setup logger
        self.logger = logging.getLogger("CoTModel")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler
        if log_to_console:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(getattr(logging, log_level.upper()))
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
        
        # File handler
        if log_to_file:
            file_handler = logging.FileHandler(self.log_file, mode='a', encoding='utf-8')
            file_handler.setLevel(getattr(logging, log_level.upper()))
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        # Separate prompt log file (if enabled)
        if self._log_prompts:
            self.prompt_log_file = self.log_dir / f"prompts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            self.prompt_log_file.touch()
    
    def log_prompt(self,
                   prompt: str,
                   prompt_type: str = "inference",
                   metadata: Optional[Dict[str, Any]] = None):
        """
        Log a prompt with optional metadata.
        
        Args:
            prompt: The prompt string
            prompt_type: Type of prompt ("inference", "training", etc.)
            metadata: Optional metadata (e.g., batch_idx, evidence info)
        """
        if not self._log_prompts:
            return
        
        separator = "=" * 80
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        log_entry = f"\n{separator}\n"
        log_entry += f"Prompt Type: {prompt_type}\n"
        log_entry += f"Timestamp: {timestamp}\n"
        
        if metadata:
            log_entry += "Metadata:\n"
            for key, value in metadata.items():
                log_entry += f"  {key}: {value}\n"
        
        log_entry += f"\nPrompt:\n{separator}\n"
        log_entry += prompt
        log_entry += f"\n{separator}\n\n"
        
        # Log to console
        # self.logger.info(f"Prompt logged ({prompt_type})")
        
        # Write to prompt log file
        if hasattr(self, 'prompt_log_file'):
            with open(self.prompt_log_file, 'a', encoding='utf-8') as f:
                f.write(log_entry)
    
    def log_feature_extraction(self,
                               features: Any,
                               audio_info: Optional[Dict[str, Any]] = None):
        """
        Log feature extraction details.
        
        Args:
            features: AcousticFeatures object or feature dict
            audio_info: Optional audio information (duration, sample_rate, etc.)
        """
        if not self._log_features:
            return
        
        self.logger.debug("Feature extraction completed")
        
        if audio_info:
            self.logger.debug(f"Audio info: {audio_info}")
        
        # Log key feature values if available
        if hasattr(features, '__dict__'):
            feature_dict = features.__dict__
            key_features = ['f0_mean', 'jitter', 'shimmer', 'formant_f1_mean', 
                           'formant_f2_mean', 'energy_var', 'breath_rate']
            
            logged_features = {}
            for key in key_features:
                if key in feature_dict and feature_dict[key] is not None:
                    value = feature_dict[key]
                    if torch is not None and isinstance(value, torch.Tensor):
                        value = value.item() if value.numel() == 1 else value.tolist()
                    logged_features[key] = value
            
            if logged_features:
                self.logger.debug(f"Key features: {logged_features}")
    
    def log_evidence_serialization(self,
                                   evidence: Any,
                                   feature_names: Optional[List[str]] = None):
        """
        Log evidence serialization.
        
        Args:
            evidence: SerializedEvidence object
            feature_names: List of feature names
        """
        self.logger.debug("Evidence serialization completed")
        
        if hasattr(evidence, 'text_prompt') and self._log_prompts:
            # The prompt will be logged separately via log_prompt
            pass
        
        if feature_names:
            self.logger.debug(f"Serialized {len(feature_names)} features")
    
    def log_reasoning(self,
                     rationale: Optional[str] = None,
                     verdict: Optional[str] = None,
                     metadata: Optional[Dict[str, Any]] = None):
        """
        Log CoT reasoning output.
        
        Args:
            rationale: Generated rationale text
            verdict: Final verdict (authentic/deepfake)
            metadata: Optional metadata (confidence, tokens, etc.)
        """
        if not self._log_reasoning:
            return
        
        if rationale:
            self.logger.info(f"Rationale: {rationale[:200]}..." if len(rationale) > 200 else f"Rationale: {rationale}")
        
        if verdict:
            self.logger.info(f"Verdict: {verdict}")
        
        if metadata:
            self.logger.debug(f"Reasoning metadata: {metadata}")
    
    def log_model_forward(self,
                         batch_size: int,
                         audio_lengths: Optional[Dict[str, Any]] = None,
                         mode: str = "inference"):
        """
        Log model forward pass information.
        
        Args:
            batch_size: Batch size
            audio_lengths: Optional audio length information
            mode: Mode ("training" or "inference")
        """
        self.logger.debug(f"Model forward pass - Mode: {mode}, Batch size: {batch_size}")
        
        if audio_lengths:
            self.logger.debug(f"Audio lengths: {audio_lengths}")
    
    def log_losses(self,
                   losses: Dict[str, float],
                   step: Optional[int] = None,
                   epoch: Optional[int] = None):
        """
        Log training losses.
        
        Args:
            losses: Dictionary of loss values
            step: Optional training step
            epoch: Optional epoch number
        """
        loss_str = ", ".join([f"{k}: {v:.4f}" for k, v in losses.items()])
        
        if epoch is not None and step is not None:
            self.logger.info(f"Epoch {epoch}, Step {step} - Losses: {loss_str}")
        elif step is not None:
            self.logger.info(f"Step {step} - Losses: {loss_str}")
        else:
            self.logger.info(f"Losses: {loss_str}")
    
    def log_prediction(self,
                      prediction: str,
                      ground_truth: Optional[str] = None,
                      confidence: Optional[float] = None):
        """
        Log model prediction.
        
        Args:
            prediction: Model prediction (authentic/deepfake)
            ground_truth: Optional ground truth label
            confidence: Optional confidence score
        """
        msg = f"Prediction: {prediction}"
        if ground_truth:
            msg += f" (Ground truth: {ground_truth})"
        if confidence is not None:
            msg += f" (Confidence: {confidence:.4f})"
        
        self.logger.info(msg)
    
    def info(self, message: str):
        """Log info message."""
        self.logger.info(message)
    
    def debug(self, message: str):
        """Log debug message."""
        self.logger.debug(message)
    
    def warning(self, message: str):
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str):
        """Log error message."""
        self.logger.error(message)
    
    def get_log_file(self) -> Path:
        """Get the path to the main log file."""
        return self.log_file
    
    def get_prompt_log_file(self) -> Optional[Path]:
        """Get the path to the prompt log file."""
        return getattr(self, 'prompt_log_file', None)


# Global logger instance (can be set by user)
_global_logger: Optional[ModelLogger] = None


def get_logger() -> Optional[ModelLogger]:
    """Get the global logger instance."""
    return _global_logger


def set_logger(logger: ModelLogger):
    """Set the global logger instance."""
    global _global_logger
    _global_logger = logger


def create_logger(**kwargs) -> ModelLogger:
    """
    Create and set a new global logger.
    
    Args:
        **kwargs: Arguments to pass to ModelLogger.__init__
        
    Returns:
        Created ModelLogger instance
    """
    logger = ModelLogger(**kwargs)
    set_logger(logger)
    return logger


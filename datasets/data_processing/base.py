"""
Abstract base classes for dataset processing and feature extraction.

This module provides abstract interfaces for downloading datasets, extracting features,
and processing audio data in a modular and extensible way.
"""

import os
import json
import math
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as AT
import torchaudio.functional as AF
from tqdm import tqdm


class BaseDatasetDownloader(ABC):
    """
    Abstract base class for downloading datasets from various sources.
    
    This class defines the interface for dataset downloaders that can handle
    different data sources like Kaggle, direct URLs, or cloud storage.
    """
    
    def __init__(self, output_dir: str, credentials: Optional[Dict[str, str]] = None):
        """
        Initialize the dataset downloader.
        
        Args:
            output_dir: Directory where the dataset will be downloaded
            credentials: Optional credentials for authentication
        """
        self.output_dir = Path(output_dir)
        self.credentials = credentials or {}
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def download(self, dataset_identifier: str) -> Path:
        """
        Download the dataset and return the path to the downloaded data.
        
        Args:
            dataset_identifier: Unique identifier for the dataset
            
        Returns:
            Path to the downloaded dataset directory
        """
        pass
    
    @abstractmethod
    def extract(self, archive_path: Path) -> Path:
        """
        Extract the downloaded archive.
        
        Args:
            archive_path: Path to the downloaded archive file
            
        Returns:
            Path to the extracted dataset directory
        """
        pass


class BaseFeatureExtractor(ABC):
    """
    Abstract base class for extracting features from audio data.
    
    This class defines the interface for feature extractors that can process
    audio files and extract various types of features like spectral, temporal,
    and perceptual features.
    """
    
    def __init__(self, device: str = "auto", sample_rate: int = 16000):
        """
        Initialize the feature extractor.
        
        Args:
            device: Device to use for computation ('auto', 'cpu', 'cuda')
            sample_rate: Target sample rate for audio processing
        """
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        self.sample_rate = sample_rate
        self.audio_extensions = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}
        
        # Suppress warnings for cleaner output
        warnings.filterwarnings("ignore")
        torch.backends.cudnn.benchmark = True
    
    def list_audio_files(self, directory: Path) -> List[Path]:
        """
        Recursively find all supported audio files in a directory.
        
        Args:
            directory: Directory to search for audio files
            
        Returns:
            List of paths to audio files, sorted alphabetically
        """
        files = [
            p for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in self.audio_extensions
        ]
        files.sort()
        return files
    
    def load_audio(self, file_path: Path) -> Tuple[torch.Tensor, int]:
        """
        Load and preprocess an audio file.
        
        Args:
            file_path: Path to the audio file
            
        Returns:
            Tuple of (audio_tensor, sample_rate)
        """
        wav, sr = torchaudio.load(str(file_path))
        
        # Convert to mono if stereo
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        
        # Resample if necessary
        if sr != self.sample_rate:
            wav = AF.resample(wav, sr, self.sample_rate)
        
        # Normalize amplitude
        wav = wav.squeeze(0)
        wav = wav / (wav.abs().max() + 1e-8)
        
        return wav, self.sample_rate
    
    @abstractmethod
    def extract_features(self, audio: torch.Tensor, sample_rate: int) -> Dict[str, Any]:
        """
        Extract features from audio data.
        
        Args:
            audio: Audio tensor of shape [T] or [B, T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing extracted features
        """
        pass
    
    @abstractmethod
    def process_dataset(self, 
                      dataset_dir: Path, 
                      output_path: Path,
                      subdirs: Optional[List[str]] = None,
                      batch_size: int = 64,
                      num_workers: int = 4) -> None:
        """
        Process an entire dataset and save features to output file.
        
        Args:
            dataset_dir: Directory containing the dataset
            output_path: Path to save the extracted features
            subdirs: Optional list of subdirectories to process
            batch_size: Batch size for processing
            num_workers: Number of worker processes
        """
        pass


class BaseAudioProcessor(ABC):
    """
    Abstract base class for audio processing operations.
    
    This class defines common audio processing utilities that can be used
    by feature extractors and other audio processing components.
    """
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize the audio processor.
        
        Args:
            sample_rate: Target sample rate for processing
        """
        self.sample_rate = sample_rate
    
    @abstractmethod
    def preprocess_audio(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """
        Preprocess audio data for feature extraction.
        
        Args:
            audio: Input audio tensor
            sample_rate: Original sample rate
            
        Returns:
            Preprocessed audio tensor
        """
        pass
    
    def to_jsonable(self, value: Any) -> Any:
        """
        Convert a value to JSON-serializable format.
        
        Args:
            value: Value to convert
            
        Returns:
            JSON-serializable value
        """
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return value.item()
            else:
                return value.detach().cpu().tolist()
        
        if isinstance(value, (np.floating,)):
            return float(value)
        
        if isinstance(value, (np.integer,)):
            return int(value)
        
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        
        return value


class DatasetProcessor:
    """
    Main processor class that coordinates dataset downloading and feature extraction.
    
    This class provides a high-level interface for processing datasets by combining
    dataset downloaders and feature extractors.
    """
    
    def __init__(self, 
                 downloader: BaseDatasetDownloader,
                 feature_extractor: BaseFeatureExtractor):
        """
        Initialize the dataset processor.
        
        Args:
            downloader: Dataset downloader instance
            feature_extractor: Feature extractor instance
        """
        self.downloader = downloader
        self.feature_extractor = feature_extractor
    
    def process_dataset(self,
                       dataset_identifier: str,
                       output_path: Path,
                       subdirs: Optional[List[str]] = None,
                       batch_size: int = 64,
                       num_workers: int = 4) -> None:
        """
        Download and process a dataset.
        
        Args:
            dataset_identifier: Identifier for the dataset to download
            output_path: Path to save the extracted features
            subdirs: Optional list of subdirectories to process
            batch_size: Batch size for processing
            num_workers: Number of worker processes
        """
        # Download the dataset
        dataset_path = self.downloader.download(dataset_identifier)
        
        # Extract features
        self.feature_extractor.process_dataset(
            dataset_path, output_path, subdirs, batch_size, num_workers
        )

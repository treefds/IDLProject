"""
Concrete implementation for the Fake or Real (FoR) dataset processing.

This module provides specific implementations for downloading and processing
the Fake or Real dataset from Kaggle, including feature extraction for
audio spoofing detection.
"""

import os
import json
import math
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import requests
import torch
import torchaudio
import torchaudio.transforms as AT
import torchaudio.functional as AF
from tqdm import tqdm

from base import (
    BaseDatasetDownloader, 
    BaseFeatureExtractor, 
    BaseAudioProcessor,
    DatasetProcessor
)


class FoRDatasetDownloader(BaseDatasetDownloader):
    """
    Dataset downloader for the Fake or Real dataset from Kaggle.
    
    This class handles downloading the dataset from Kaggle's API and extracting
    the archive to the specified directory.
    """
    
    def __init__(self, output_dir: str, kaggle_credentials: Optional[Dict[str, str]] = None):
        """
        Initialize the FoR dataset downloader.
        
        Args:
            output_dir: Directory where the dataset will be downloaded
            kaggle_credentials: Kaggle API credentials (username and key)
        """
        super().__init__(output_dir, kaggle_credentials)
        self.dataset_url = "https://www.kaggle.com/api/v1/datasets/download/mohammedabdeldayem/the-fake-or-real-dataset"
        self._setup_kaggle_credentials()
    
    def _setup_kaggle_credentials(self) -> None:
        """Setup Kaggle API credentials for authentication."""
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(exist_ok=True)
        
        kaggle_json = kaggle_dir / "kaggle.json"
        
        # Use provided credentials or default placeholder
        credentials = {
            "username": self.credentials.get("username", "xxx"),
            "key": self.credentials.get("key", "xxx")
        }
        
        with open(kaggle_json, "w") as f:
            json.dump(credentials, f)
        
        # Set proper permissions for security
        os.chmod(kaggle_json, 0o600)
    
    def download(self, dataset_identifier: str = "the-fake-or-real-dataset") -> Path:
        """
        Download the Fake or Real dataset from Kaggle.
        
        Args:
            dataset_identifier: Dataset identifier (not used for this implementation)
            
        Returns:
            Path to the downloaded dataset directory
        """
        output_zip = self.output_dir / "the-fake-or-real-dataset.zip"
        
        print("🚀 Downloading Fake or Real dataset from Kaggle...")
        
        # Download with progress bar
        response = requests.get(self.dataset_url, stream=True)
        total_size = int(response.headers.get("content-length", 0))
        block_size = 1024
        
        with open(output_zip, "wb") as f, tqdm(
            total=total_size, 
            unit="iB", 
            unit_scale=True, 
            desc="Downloading"
        ) as bar:
            for chunk in response.iter_content(block_size):
                size = f.write(chunk)
                bar.update(size)
        
        print(f"✅ Download completed: {output_zip}")
        
        # Extract the dataset
        return self.extract(output_zip)
    
    def extract(self, archive_path: Path) -> Path:
        """
        Extract the downloaded dataset archive.
        
        Args:
            archive_path: Path to the downloaded zip file
            
        Returns:
            Path to the extracted dataset directory
        """
        extract_path = self.output_dir / "the-fake-or-real-dataset"
        extract_path.mkdir(exist_ok=True)
        
        print("📦 Extracting dataset...")
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(extract_path)
        
        print("✅ Extraction completed.")
        return extract_path


class FoRAudioProcessor(BaseAudioProcessor):
    """
    Audio processor for the Fake or Real dataset.
    
    This class provides audio preprocessing utilities specifically designed
    for the FoR dataset's audio characteristics.
    """
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize the FoR audio processor.
        
        Args:
            sample_rate: Target sample rate for processing
        """
        super().__init__(sample_rate)
    
    def preprocess_audio(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """
        Preprocess audio data for FoR dataset.
        
        Args:
            audio: Input audio tensor
            sample_rate: Original sample rate
            
        Returns:
            Preprocessed audio tensor
        """
        # Convert to mono if stereo
        if audio.dim() > 1 and audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        # Resample if necessary
        if sample_rate != self.sample_rate:
            audio = AF.resample(audio, sample_rate, self.sample_rate)
        
        # Normalize amplitude
        audio = audio.squeeze(0)
        audio = audio / (audio.abs().max() + 1e-8)
        
        return audio


class FoRFeatureExtractor(BaseFeatureExtractor):
    """
    Feature extractor for the Fake or Real dataset.
    
    This class extracts various audio features including spectral, temporal,
    and perceptual features that are useful for spoofing detection.
    """
    
    def __init__(self, device: str = "auto", sample_rate: int = 16000):
        """
        Initialize the FoR feature extractor.
        
        Args:
            device: Device to use for computation
            sample_rate: Target sample rate for audio processing
        """
        super().__init__(device, sample_rate)
        self.audio_processor = FoRAudioProcessor(sample_rate)
    
    def energy_silence_features(self, 
                               audio: torch.Tensor, 
                               sample_rate: int, 
                               hop_length: int = 256, 
                               silence_threshold: float = -40.0) -> Dict[str, torch.Tensor]:
        """
        Extract energy and silence-related features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T]
            sample_rate: Sample rate of the audio
            hop_length: Hop length for frame analysis
            silence_threshold: Threshold in dB for silence detection
            
        Returns:
            Dictionary containing energy and silence features
        """
        B, T = audio.shape
        
        # Pad audio to ensure complete frames
        n_frames = math.ceil(T / hop_length) * hop_length
        audio_padded = torch.nn.functional.pad(audio, (0, n_frames - T))
        
        # Extract frames
        frames = audio_padded.unfold(dimension=1, size=hop_length, step=hop_length)
        energy = (frames ** 2).mean(dim=2) + 1e-12
        
        # Convert to dB
        ref_energy = energy.amax(dim=1, keepdim=True)
        energy_db = 10 * torch.log10(energy / ref_energy + 1e-12)
        
        # Silence detection
        silence_mask = energy_db < silence_threshold
        
        # Calculate silence statistics
        silence_ratio = silence_mask.float().mean(dim=1)
        
        # Count silence segments
        silence_long = silence_mask.long()
        silence_padded = torch.nn.functional.pad(silence_long, (1, 0), value=0)
        silence_count = ((silence_padded[:, 1:] - silence_padded[:, :-1]) == 1).sum(dim=1).float()
        
        # Mean silence duration
        mean_silence_duration = torch.where(
            silence_count > 0,
            silence_mask.sum(dim=1).float() / silence_count,
            torch.zeros_like(silence_count)
        ) * (hop_length / sample_rate)
        
        # Energy statistics
        energy_mean = energy.mean(dim=1)
        energy_std = energy.std(dim=1)
        
        # Energy slope (temporal trend)
        time_indices = torch.arange(energy.shape[1], device=audio.device).float()
        time_indices = (time_indices - time_indices.mean()) / (time_indices.std() + 1e-8)
        energy_slope = ((energy * time_indices).mean(dim=1) - 
                       energy.mean(dim=1) * time_indices.mean()) / (time_indices.var() + 1e-8)
        
        # Energy peaks
        energy_peaks = (energy > (energy_mean[:, None] + 1.5 * energy_std[:, None])).sum(dim=1)
        
        return {
            "silence_ratio": silence_ratio,
            "silence_count": silence_count,
            "silence_mean_duration": mean_silence_duration,
            "energy_mean": energy_mean,
            "energy_std": energy_std,
            "energy_slope": energy_slope,
            "energy_peak_count": energy_peaks,
        }
    
    def spectral_features(self, 
                         audio: torch.Tensor, 
                         sample_rate: int,
                         n_fft: int = 1024,
                         hop_length: int = 256,
                         n_mels: int = 80,
                         n_mfcc: int = 13) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, 
                                                   torch.Tensor, torch.Tensor, torch.Tensor, 
                                                   torch.Tensor, torch.Tensor]:
        """
        Extract spectral features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T]
            sample_rate: Sample rate of the audio
            n_fft: FFT size
            hop_length: Hop length for STFT
            n_mels: Number of mel filter banks
            n_mfcc: Number of MFCC coefficients
            
        Returns:
            Tuple containing various spectral features
        """
        # Initialize transforms
        spectrogram = AT.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2.0).to(self.device)
        mel_spectrogram = AT.MelSpectrogram(
            sample_rate=sample_rate, 
            n_fft=n_fft, 
            hop_length=hop_length,
            n_mels=n_mels, 
            power=2.0
        ).to(self.device)
        mfcc = AT.MFCC(
            sample_rate=sample_rate, 
            n_mfcc=n_mfcc,
            melkwargs={"n_fft": n_fft, "hop_length": hop_length, "n_mels": n_mels}
        ).to(self.device)
        
        # Extract features
        spec = spectrogram(audio)
        mel = mel_spectrogram(audio)
        mfcc_coeffs = mfcc(audio)
        
        # Spectral entropy
        spec_normalized = spec / (spec.sum(dim=1, keepdim=True) + 1e-12)
        spectral_entropy = -(spec_normalized * (spec_normalized + 1e-12).log()).sum(dim=1).mean(dim=1)
        
        # Spectral flatness
        geometric_mean = torch.exp(spec.clamp_min(1e-12).log().mean(dim=1))
        arithmetic_mean = spec.mean(dim=1) + 1e-12
        spectral_flatness = (geometric_mean / arithmetic_mean).mean(dim=1)
        
        # Mel patch features
        B, M, T = mel.shape
        if T <= 50:
            mel_patch = mel.mean(dim=(1, 2))
        else:
            k = T // 50
            mel_cut = mel[:, :, :k*50]
            mel_patch = mel_cut.view(B, M, k, 50).mean(dim=(2, 3)).mean(dim=1)
        
        # MFCC statistics
        mfcc_mean = mfcc_coeffs.mean(dim=2)
        mfcc_std = mfcc_coeffs.std(dim=2)
        
        return (spec, mel, mfcc_coeffs, spectral_entropy, spectral_flatness, 
                mel_patch, mfcc_mean, mfcc_std)
    
    def extract_features(self, audio: torch.Tensor, sample_rate: int) -> Dict[str, Any]:
        """
        Extract comprehensive features from audio data.
        
        Args:
            audio: Audio tensor of shape [T] or [B, T]
            sample_rate: Sample rate of the audio
            
        Returns:
            Dictionary containing extracted features
        """
        # Ensure batch dimension
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Extract energy and silence features
        energy_silence_feats = self.energy_silence_features(audio, sample_rate)
        
        # Extract spectral features
        (spec, mel, mfcc_coeffs, spectral_entropy, spectral_flatness, 
         mel_patch, mfcc_mean, mfcc_std) = self.spectral_features(audio, sample_rate)
        
        # Combine features
        features = {
            "mfcc_1_mean": self.audio_processor.to_jsonable(mfcc_mean[0, 0]),
            "mfcc_1_std": self.audio_processor.to_jsonable(mfcc_std[0, 0]),
            "mel_patch_energy_mean": self.audio_processor.to_jsonable(mel_patch[0]),
            "silence_ratio": self.audio_processor.to_jsonable(energy_silence_feats["silence_ratio"][0]),
            "silence_count": self.audio_processor.to_jsonable(energy_silence_feats["silence_count"][0]),
            "silence_mean_duration": self.audio_processor.to_jsonable(energy_silence_feats["silence_mean_duration"][0]),
            "energy_mean": self.audio_processor.to_jsonable(energy_silence_feats["energy_mean"][0]),
            "energy_std": self.audio_processor.to_jsonable(energy_silence_feats["energy_std"][0]),
            "energy_slope": self.audio_processor.to_jsonable(energy_silence_feats["energy_slope"][0]),
            "energy_peak_count": self.audio_processor.to_jsonable(energy_silence_feats["energy_peak_count"][0]),
            "spectral_entropy_mean": self.audio_processor.to_jsonable(spectral_entropy[0]),
            "spectral_flatness_mean": self.audio_processor.to_jsonable(spectral_flatness[0]),
        }
        
        return features
    
    def process_dataset(self, 
                       dataset_dir: Path, 
                       output_path: Path,
                       subdirs: Optional[List[str]] = None,
                       batch_size: int = 64,
                       num_workers: int = 4) -> None:
        """
        Process the entire FoR dataset and extract features.
        
        Args:
            dataset_dir: Directory containing the dataset
            output_path: Path to save the extracted features
            subdirs: List of subdirectories to process
            batch_size: Batch size for processing
            num_workers: Number of worker processes
        """
        # Default subdirs for FoR dataset
        if subdirs is None:
            subdirs = ["training", "validation", "testing"]
        
        # Collect audio files
        audio_files = []
        for subdir in subdirs:
            subdir_path = dataset_dir / "for-2sec" / "for-2seconds" / subdir
            if subdir_path.exists():
                audio_files.extend(self.list_audio_files(subdir_path))
        
        if not audio_files:
            raise FileNotFoundError(f"No audio files found in subdirs: {subdirs}")
        
        print(f"Found {len(audio_files)} audio files.")
        
        # Create dataset class
        class AudioDataset(torch.utils.data.Dataset):
            def __init__(self, files: List[Path], target_sr: int = 16000):
                self.files = files
                self.sr = target_sr
            
            def __len__(self):
                return len(self.files)
            
            def __getitem__(self, idx):
                path = str(self.files[idx])
                wav, sr = torchaudio.load(path)
                
                # Convert to mono if stereo
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                
                # Resample if necessary
                if sr != self.sr:
                    wav = AF.resample(wav, sr, self.sr)
                
                # Normalize
                wav = wav.squeeze(0)
                wav = wav / (wav.abs().max() + 1e-8)
                
                return wav, self.sr, path
        
        def collate_fn(batch):
            from torch.nn.utils.rnn import pad_sequence
            waves, srs, paths = zip(*batch)
            lengths = torch.tensor([w.shape[0] for w in waves], dtype=torch.long)
            waves = pad_sequence(waves, batch_first=True, padding_value=0.0)
            return waves, int(srs[0]), lengths, list(paths)
        
        # Create data loader
        dataset = AudioDataset(audio_files, target_sr=self.sample_rate)
        dataloader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=num_workers, 
            pin_memory=True, 
            collate_fn=collate_fn
        )
        
        # Process dataset
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w", encoding="utf-8") as f, torch.inference_mode():
            pbar = tqdm(total=len(dataset), desc="Extracting features", unit="utt")
            
            for waves, sr_loaded, lengths, paths in dataloader:
                waves = waves.to(self.device, non_blocking=True)
                
                # Extract features for each sample in the batch
                for i in range(waves.size(0)):
                    audio_sample = waves[i]
                    features = self.extract_features(audio_sample, sr_loaded)
                    
                    # Create record
                    record = {
                        "audio_path": str(Path(paths[i]).relative_to(dataset_dir)),
                        "features": features
                    }
                    
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                
                pbar.update(waves.size(0))
        
        print(f"✅ Feature extraction completed: {output_path}")


def create_for_processor(output_dir: str, 
                       kaggle_credentials: Optional[Dict[str, str]] = None,
                       device: str = "auto") -> DatasetProcessor:
    """
    Create a complete FoR dataset processor.
    
    Args:
        output_dir: Directory for dataset and features
        kaggle_credentials: Kaggle API credentials
        device: Device for feature extraction
        
    Returns:
        Configured dataset processor
    """
    downloader = FoRDatasetDownloader(output_dir, kaggle_credentials)
    feature_extractor = FoRFeatureExtractor(device=device)
    
    return DatasetProcessor(downloader, feature_extractor)

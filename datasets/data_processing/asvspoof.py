"""
Concrete implementation for the ASVspoof 2019 dataset processing.

This module provides specific implementations for downloading and processing
the ASVspoof 2019 dataset, including advanced feature extraction for
anti-spoofing research.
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

# Optional dependencies for advanced features
try:
    import torchcrepe
    HAS_CREPE = True
except ImportError:
    HAS_CREPE = False

try:
    from nnAudio.features import CQT
    HAS_NNAUDIO = True
except ImportError:
    HAS_NNAUDIO = False


class ASVspoofDatasetDownloader(BaseDatasetDownloader):
    """
    Dataset downloader for the ASVspoof 2019 dataset from Kaggle.
    
    This class handles downloading the ASVspoof 2019 dataset from Kaggle's API
    and extracting the archive to the specified directory.
    """
    
    def __init__(self, output_dir: str, kaggle_credentials: Optional[Dict[str, str]] = None):
        """
        Initialize the ASVspoof dataset downloader.
        
        Args:
            output_dir: Directory where the dataset will be downloaded
            kaggle_credentials: Kaggle API credentials (username and key)
        """
        super().__init__(output_dir, kaggle_credentials)
        self.dataset_url = "https://www.kaggle.com/api/v1/datasets/download/awsaf49/asvpoof-2019-dataset"
        self._setup_kaggle_credentials()
    
    def _setup_kaggle_credentials(self) -> None:
        """Setup Kaggle API credentials for authentication."""
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(exist_ok=True)
        
        kaggle_json = kaggle_dir / "kaggle.json"
        
        # Use provided credentials or default placeholder
        credentials = {
            "username": self.credentials.get("username", ""),
            "key": self.credentials.get("key", "")
        }
        
        with open(kaggle_json, "w") as f:
            json.dump(credentials, f)
        
        # Set proper permissions for security
        os.chmod(kaggle_json, 0o600)
    
    def download(self, dataset_identifier: str = "asvspoof-2019-dataset") -> Path:
        """
        Download the ASVspoof 2019 dataset from Kaggle.
        
        Args:
            dataset_identifier: Dataset identifier (not used for this implementation)
            
        Returns:
            Path to the downloaded dataset directory
        """
        output_zip = self.output_dir / "asvspoof-2019-dataset.zip"
        
        print("🚀 Downloading ASVspoof 2019 dataset from Kaggle...")
        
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
        extract_path = self.output_dir / "asvspoof-2019-dataset"
        
        print("📦 Extracting dataset...")
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(extract_path)
        
        print("✅ Extraction completed.")
        return extract_path


class ASVspoofAudioProcessor(BaseAudioProcessor):
    """
    Audio processor for the ASVspoof 2019 dataset.
    
    This class provides audio preprocessing utilities specifically designed
    for the ASVspoof dataset's audio characteristics and requirements.
    """
    
    def __init__(self, sample_rate: int = 16000):
        """
        Initialize the ASVspoof audio processor.
        
        Args:
            sample_rate: Target sample rate for processing
        """
        super().__init__(sample_rate)
    
    def preprocess_audio(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """
        Preprocess audio data for ASVspoof dataset.
        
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


class ASVspoofFeatureExtractor(BaseFeatureExtractor):
    """
    Advanced feature extractor for the ASVspoof 2019 dataset.
    
    This class extracts comprehensive audio features including spectral, temporal,
    perceptual, and advanced features that are specifically useful for anti-spoofing
    research and detection.
    """
    
    def __init__(self, 
                 device: str = "auto", 
                 sample_rate: int = 16000,
                 enable_pitch: bool = False,
                 enable_phase: bool = False,
                 enable_cqt: bool = False):
        """
        Initialize the ASVspoof feature extractor.
        
        Args:
            device: Device to use for computation
            sample_rate: Target sample rate for audio processing
            enable_pitch: Enable pitch-related features (requires torchcrepe)
            enable_phase: Enable phase-related features
            enable_cqt: Enable CQT features (requires nnAudio)
        """
        super().__init__(device, sample_rate)
        self.audio_processor = ASVspoofAudioProcessor(sample_rate)
        self.enable_pitch = enable_pitch and HAS_CREPE
        self.enable_phase = enable_phase
        self.enable_cqt = enable_cqt and HAS_NNAUDIO
        
        # Initialize CQT layer if enabled
        self.cqt_layer = None
        if self.enable_cqt:
            self.cqt_layer = CQT(
                sr=sample_rate, 
                hop_length=256, 
                fmin=32.7, 
                fmax=sample_rate/2,
                bins_per_octave=48, 
                output_format="Magnitude"
            ).to(self.device)
    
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
    
    def phase_features(self, 
                      audio: torch.Tensor, 
                      sample_rate: int,
                      n_fft: int = 1024,
                      hop_length: int = 256) -> Dict[str, torch.Tensor]:
        """
        Extract phase-related features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T]
            sample_rate: Sample rate of the audio
            n_fft: FFT size
            hop_length: Hop length for STFT
            
        Returns:
            Dictionary containing phase features
        """
        # Compute STFT with complex output
        stft = torch.stft(
            audio, 
            n_fft=n_fft, 
            hop_length=hop_length,
            win_length=n_fft, 
            window=torch.hann_window(n_fft, device=audio.device),
            return_complex=True, 
            center=True
        )
        
        # Extract phase
        phase = torch.angle(stft)
        
        # Phase statistics
        cos_phase = torch.cos(phase).mean(dim=(1, 2))
        
        return {
            "cosphase_dct_1": cos_phase,
            "phase_mgdcc_mean": cos_phase,  # Simplified placeholder
        }
    
    def cqt_features(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract CQT (Constant-Q Transform) features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T]
            
        Returns:
            Dictionary containing CQT features
        """
        if not self.enable_cqt or self.cqt_layer is None:
            return {}
        
        # Compute CQT
        cqt_mag = self.cqt_layer(audio)
        log_cqt = torch.log(cqt_mag + 1e-10)
        
        # CQCC-like features
        cqcc_mean = log_cqt.mean(dim=(1, 2))
        
        return {
            "cqcc_mean_1": cqcc_mean,
        }
    
    def pitch_features(self, 
                      audio: torch.Tensor, 
                      sample_rate: int,
                      hop_length: int = 320) -> Dict[str, torch.Tensor]:
        """
        Extract pitch-related features from audio.
        
        Args:
            audio: Audio tensor of shape [B, T]
            sample_rate: Sample rate of the audio
            hop_length: Hop length for pitch analysis
            
        Returns:
            Dictionary containing pitch features
        """
        if not self.enable_pitch:
            return {}
        
        # Predict F0 using torchcrepe
        f0 = torchcrepe.predict(
            audio, 
            sample_rate, 
            hop_length,
            fmin=50.0, 
            fmax=550.0, 
            model='tiny',
            batch_size=audio.size(0), 
            device=audio.device, 
            pad=True
        )
        
        # Voiced/unvoiced detection
        voiced = f0 > 1.0
        voiced_fraction = voiced.float().mean(dim=1)
        
        # F0 statistics
        f0_median = torch.median(
            torch.where(voiced, f0, torch.tensor(float('inf'), device=f0.device)), 
            dim=1
        ).values
        
        return {
            "voiced_fraction": voiced_fraction,
            "f0_median": f0_median,
        }
    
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
        
        # Extract basic features
        energy_silence_feats = self.energy_silence_features(audio, sample_rate)
        (spec, mel, mfcc_coeffs, spectral_entropy, spectral_flatness, 
         mel_patch, mfcc_mean, mfcc_std) = self.spectral_features(audio, sample_rate)
        
        # Combine basic features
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
        
        # Add optional features
        if self.enable_phase:
            phase_feats = self.phase_features(audio, sample_rate)
            features.update({
                "cosphase_dct_1": self.audio_processor.to_jsonable(phase_feats["cosphase_dct_1"][0]),
                "phase_mgdcc_mean": self.audio_processor.to_jsonable(phase_feats["phase_mgdcc_mean"][0]),
            })
        
        if self.enable_cqt:
            cqt_feats = self.cqt_features(audio)
            features.update({
                "cqcc_mean_1": self.audio_processor.to_jsonable(cqt_feats["cqcc_mean_1"][0]),
            })
        
        if self.enable_pitch:
            pitch_feats = self.pitch_features(audio, sample_rate)
            features.update({
                "voiced_fraction": self.audio_processor.to_jsonable(pitch_feats["voiced_fraction"][0]),
                "f0_median": self.audio_processor.to_jsonable(pitch_feats["f0_median"][0]),
            })
        
        return features
    
    def process_dataset(self, 
                       dataset_dir: Path, 
                       output_path: Path,
                       subdirs: Optional[List[str]] = None,
                       batch_size: int = 64,
                       num_workers: int = 4) -> None:
        """
        Process the entire ASVspoof dataset and extract features.
        
        Args:
            dataset_dir: Directory containing the dataset
            output_path: Path to save the extracted features
            subdirs: List of subdirectories to process
            batch_size: Batch size for processing
            num_workers: Number of worker processes
        """
        # Default subdirs for ASVspoof dataset
        if subdirs is None:
            subdirs = ["LA", "PA"]
        
        # Collect audio files
        audio_files = []
        for subdir in subdirs:
            subdir_path = dataset_dir / subdir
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
                    
                    # Create record with shortened path
                    audio_path = self._shorten_path(Path(paths[i]))
                    record = {
                        "audio_path": str(audio_path),
                        "features": features
                    }
                    
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                
                pbar.update(waves.size(0))
        
        print(f"✅ Feature extraction completed: {output_path}")
    
    def _shorten_path(self, path: Path) -> Path:
        """
        Shorten the path to start from LA or PA directory.
        
        Args:
            path: Full path to the audio file
            
        Returns:
            Shortened path starting from LA or PA
        """
        for anchor in ("LA", "PA"):
            if anchor in path.parts:
                anchor_idx = path.parts.index(anchor)
                return Path("/".join(path.parts[anchor_idx:]))
        
        return path.name  # Fallback to filename only


def create_asvspoof_processor(output_dir: str, 
                            kaggle_credentials: Optional[Dict[str, str]] = None,
                            device: str = "auto",
                            enable_pitch: bool = False,
                            enable_phase: bool = False,
                            enable_cqt: bool = False) -> DatasetProcessor:
    """
    Create a complete ASVspoof dataset processor.
    
    Args:
        output_dir: Directory for dataset and features
        kaggle_credentials: Kaggle API credentials
        device: Device for feature extraction
        enable_pitch: Enable pitch-related features
        enable_phase: Enable phase-related features
        enable_cqt: Enable CQT features
        
    Returns:
        Configured dataset processor
    """
    downloader = ASVspoofDatasetDownloader(output_dir, kaggle_credentials)
    feature_extractor = ASVspoofFeatureExtractor(
        device=device,
        enable_pitch=enable_pitch,
        enable_phase=enable_phase,
        enable_cqt=enable_cqt
    )
    
    return DatasetProcessor(downloader, feature_extractor)

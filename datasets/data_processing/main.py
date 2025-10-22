"""
Main script for processing datasets using the refactored modules.

This script demonstrates how to use the abstract dataset processors
to download and extract features from both FoR and ASVspoof datasets.
"""

import argparse
from pathlib import Path
from typing import Optional

from for import create_for_processor
from asvspoof import create_asvspoof_processor


def process_for_dataset(output_dir: str,
                       kaggle_username: Optional[str] = None,
                       kaggle_key: Optional[str] = None,
                       device: str = "auto") -> None:
    """
    Process the Fake or Real (FoR) dataset.
    
    Args:
        output_dir: Directory for dataset and features
        kaggle_username: Kaggle username for API access
        kaggle_key: Kaggle API key for authentication
        device: Device for feature extraction
    """
    print("=" * 60)
    print("Processing Fake or Real (FoR) Dataset")
    print("=" * 60)
    
    # Setup credentials
    credentials = {}
    if kaggle_username and kaggle_key:
        credentials = {
            "username": kaggle_username,
            "key": kaggle_key
        }
    
    # Create processor
    processor = create_for_processor(
        output_dir=output_dir,
        kaggle_credentials=credentials,
        device=device
    )
    
    # Process dataset
    dataset_path = processor.downloader.download()
    output_path = Path(output_dir) / "for_features.jsonl"
    
    processor.feature_extractor.process_dataset(
        dataset_path=dataset_path,
        output_path=output_path,
        subdirs=["training", "validation", "testing"],
        batch_size=64,
        num_workers=8
    )
    
    print(f"✅ FoR dataset processing completed!")
    print(f"📁 Dataset location: {dataset_path}")
    print(f"📊 Features saved to: {output_path}")


def process_asvspoof_dataset(output_dir: str,
                           kaggle_username: Optional[str] = None,
                           kaggle_key: Optional[str] = None,
                           device: str = "auto",
                           enable_pitch: bool = False,
                           enable_phase: bool = False,
                           enable_cqt: bool = False) -> None:
    """
    Process the ASVspoof 2019 dataset.
    
    Args:
        output_dir: Directory for dataset and features
        kaggle_username: Kaggle username for API access
        kaggle_key: Kaggle API key for authentication
        device: Device for feature extraction
        enable_pitch: Enable pitch-related features
        enable_phase: Enable phase-related features
        enable_cqt: Enable CQT features
    """
    print("=" * 60)
    print("Processing ASVspoof 2019 Dataset")
    print("=" * 60)
    
    # Setup credentials
    credentials = {}
    if kaggle_username and kaggle_key:
        credentials = {
            "username": kaggle_username,
            "key": kaggle_key
        }
    
    # Create processor
    processor = create_asvspoof_processor(
        output_dir=output_dir,
        kaggle_credentials=credentials,
        device=device,
        enable_pitch=enable_pitch,
        enable_phase=enable_phase,
        enable_cqt=enable_cqt
    )
    
    # Process dataset
    dataset_path = processor.downloader.download()
    output_path = Path(output_dir) / "asvspoof_features.jsonl"
    
    processor.feature_extractor.process_dataset(
        dataset_path=dataset_path,
        output_path=output_path,
        subdirs=["LA", "PA"],
        batch_size=128,
        num_workers=8
    )
    
    print(f"✅ ASVspoof dataset processing completed!")
    print(f"📁 Dataset location: {dataset_path}")
    print(f"📊 Features saved to: {output_path}")


def main():
    """Main function to run dataset processing."""
    parser = argparse.ArgumentParser(description="Process audio datasets for spoofing detection")
    
    # Dataset selection
    parser.add_argument("--dataset", 
                       choices=["for", "asvspoof", "both"], 
                       default="both",
                       help="Dataset to process")
    
    # Output directory
    parser.add_argument("--output-dir", 
                       type=str, 
                       default="./datasets",
                       help="Output directory for datasets and features")
    
    # Kaggle credentials
    parser.add_argument("--kaggle-username", 
                       type=str, 
                       help="Kaggle username for API access")
    parser.add_argument("--kaggle-key", 
                       type=str, 
                       help="Kaggle API key for authentication")
    
    # Processing options
    parser.add_argument("--device", 
                       choices=["auto", "cpu", "cuda"], 
                       default="auto",
                       help="Device for feature extraction")
    
    # Advanced features for ASVspoof
    parser.add_argument("--enable-pitch", 
                       action="store_true",
                       help="Enable pitch-related features (requires torchcrepe)")
    parser.add_argument("--enable-phase", 
                       action="store_true",
                       help="Enable phase-related features")
    parser.add_argument("--enable-cqt", 
                       action="store_true",
                       help="Enable CQT features (requires nnAudio)")
    
    args = parser.parse_args()
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Process datasets
    if args.dataset in ["for", "both"]:
        process_for_dataset(
            output_dir=args.output_dir,
            kaggle_username=args.kaggle_username,
            kaggle_key=args.kaggle_key,
            device=args.device
        )
    
    if args.dataset in ["asvspoof", "both"]:
        process_asvspoof_dataset(
            output_dir=args.output_dir,
            kaggle_username=args.kaggle_username,
            kaggle_key=args.kaggle_key,
            device=args.device,
            enable_pitch=args.enable_pitch,
            enable_phase=args.enable_phase,
            enable_cqt=args.enable_cqt
        )
    
    print("\n" + "=" * 60)
    print("🎉 All dataset processing completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

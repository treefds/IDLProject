import os
import sys
import json
import time
import random
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# --- 1. Setup Paths and Imports ---
sys.path.append('third_party/Matcha-TTS')

try:
    from cosyvoice.cli.cosyvoice import CosyVoice2
    from cosyvoice.utils.file_utils import load_wav
except ImportError as e:
    print(f"Error: Could not import CosyVoice components. {e}")
    print("Please ensure 'CosyVoice' is installed and paths are correct.")
    sys.exit(1)

import torch
import torchaudio
import numpy as np 

# --- 2. Initialize Model and Constants ---
print("Initializing CosyVoice2... (This may take a moment)")
try:
    cosyvoice = CosyVoice2('pretrained_models/CosyVoice2-0.5B', load_jit=False, load_trt=False, fp16=False)
    print("--- CosyVoice2 initialized successfully ---")
except Exception as e:
    print(f"Error initializing CosyVoice2 model: {e}")
    print("Make sure 'pretrained_models/CosyVoice2-0.5B' exists.")
    sys.exit(1)

# Define output directory
OUT_DIR = Path("/ocean/projects/cis250230p/shared/data/Voxceleb_Cosyvoice2/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True) # Base output dir

# Define input CSV
CSV_PATH = Path("/ocean/projects/cis250230p/shared/data/Voxceleb/voxceleb_training_data_efficient.csv")

# Prompt audio must be 16kHz
PROMPT_SAMPLING_RATE = 16000 
# Model output sample rate
MODEL_SAMPLING_RATE = cosyvoice.sample_rate
print(f"Model output sampling rate: {MODEL_SAMPLING_RATE}")

# --- 3. Load and Prepare CSV Data ---
print(f"Loading CSV from {CSV_PATH}")
if not CSV_PATH.exists():
    print(f"Error: CSV file not found at {CSV_PATH}")
    sys.exit(1)
    
try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    print(f"Error reading CSV file: {e}")
    sys.exit(1)

print(f"Original CSV has {len(df)} rows.")
df.drop_duplicates(subset=['speaker_id', 'sample_path', 'target_transcript'], inplace=True, keep='first')
print(f"Processing {len(df)} unique (speaker, prompt, target) combinations.")

# --- 4. Main Generation Loop ---
print(f"Starting generation... Outputs will be saved to subdirectories in {OUT_DIR}")
for index, row in tqdm(df.iterrows(), total=len(df), desc="Generating audio"):
    
    try:
        speaker_id = str(row['speaker_id']) # Ensure speaker_id is a string

        # --- *** MODIFICATION: Create speaker-specific directory *** ---
        speaker_out_dir = OUT_DIR / speaker_id
        speaker_out_dir.mkdir(parents=True, exist_ok=True)
        # --- *** End Modification *** ---

        # Define file paths *inside* the new speaker directory
        base_filename = f"{speaker_id}_{index:07d}"
        output_wav_path = speaker_out_dir / f"{base_filename}.wav"
        output_json_path = speaker_out_dir / f"{base_filename}.json"

        if output_wav_path.exists() and output_json_path.exists():
            continue
        
        # Get the rest of the data
        sample_path = row['sample_path']
        sample_transcript = str(row['sample_transcript'])
        target_transcript = str(row['target_transcript'])

        # 1. Load the prompt audio at 16000 Hz
        prompt_wav_16k = load_wav(sample_path, PROMPT_SAMPLING_RATE)
        
        # 2. Call the inference function
        inference_results = cosyvoice.inference_zero_shot(
            target_transcript,
               sample_transcript,   # tts_text
            prompt_wav_16k,      # prompt_speech_16k
            stream=False
        )

        # 3. Save the audio using torchaudio
        output_wav_tensor = None
        for i, result_dict in enumerate(inference_results):
            output_wav_tensor = result_dict['tts_speech']
            
            torchaudio.save(
                str(output_wav_path),  # Convert Path object to string
                output_wav_tensor,
                MODEL_SAMPLING_RATE
            )
            break 
        
        if output_wav_tensor is None:
            print(f"\nWarning: No audio generated for row {index}. Skipping.")
            continue
            
        # 4. Save the metadata JSON file
        metadata = {
            "speaker_id": speaker_id,
            "sample_path": sample_path,
            "sample_transcript": sample_transcript,
            "target_transcript": target_transcript,
            "generation_model": "CosyVoice2",
            "generated_wav_path": str(output_wav_path) # Path now includes speaker dir
        }
        
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=4)

    except Exception as e:
        print(f"\n--- ERROR ---")
        print(f"Failed to process row {index} (Speaker: {speaker_id})")
        print(f"Sample Path: {sample_path}")
        print(f"Target Text: {target_transcript}")
        print(f"Error: {e}")
        print(f"-------------")
        
        if output_wav_path.exists():
            os.remove(output_wav_path)
        if output_json_path.exists():
            os.remove(output_json_path)
            
print("\n--- Generation Complete ---")
print(f"All outputs saved to speaker subdirectories in: {OUT_DIR.resolve()}")
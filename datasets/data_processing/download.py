import os
from datasets import load_dataset
import soundfile as sf
from pathlib import Path
import collections
import tqdm
import json

# 1. SET A NEW CACHE FOR *ALL* OF HUGGING FACE
#    This path MUST have a lot of free space.
new_cache_path = "/ocean/projects/cis250230p/shared/hf_cache" # Corrected your path
os.environ["HF_HOME"] = new_cache_path

# 2. RUN YOUR CODE
output_base_dir = Path("./voxceleb2_wav_export")
output_base_dir.mkdir(exist_ok=True)

# --- MODIFICATION: Start with a FRESH counter every time ---
# This dictionary will keep track of the file count (00000, 00001, etc.)
# We do NOT scan the filesystem.
speaker_file_counts = collections.defaultdict(int)

print("Loading dataset...")
dataset = load_dataset(
    "acul3/voxceleb2",
    cache_dir=new_cache_path
)
print("--- Successfully downloaded and loaded dataset! ---")

# 3. EXPORT AUDIO FILES PARTITIONED BY SPEAKER
print("Starting audio export...")

# Iterate over all available splits (e.g., 'train', 'validation', 'test')
for split in dataset.keys():
    print(f"Processing split: {split}...")
    split_dataset = dataset[split]
    
    split_dir = output_base_dir / split
    split_dir.mkdir(exist_ok=True)

    # Use tqdm for a progress bar
    for item in tqdm.tqdm(split_dataset, desc=f"Exporting {split}"):
        try:
            # Get the speaker_id
            speaker_id = item["speaker_id"]
            
            # --- NAMING LOGIC (Starts from 0) ---
            # Get the next available file number for this speaker
            file_index = speaker_file_counts[speaker_id]
            
            # Create a unique filename
            base_filename = f"{file_index:05d}"
            
            # Create the speaker's directory (e.g., .../train/id00012)
            speaker_dir = split_dir / speaker_id
            
            wav_output_path = speaker_dir / f"{base_filename}.wav"
            json_output_path = speaker_dir / f"{base_filename}.json"

            # --- MODIFICATION: Your skipping logic ---
            # We must increment the counter *before* skipping,
            # so the next item for this speaker gets the next ID.
            speaker_file_counts[speaker_id] += 1
            
            if json_output_path.exists():
                continue
                try:
                    with open(json_output_path, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                    
                    # Compare transcripts
                    if existing_data.get("transcription") == item["transcription"]:
                        continue  # Skip, already processed and matches
                        
                except Exception as e:
                    # File might be corrupt, so we'll overwrite it
                    print(f"Warning: Could not read existing json {json_output_path}. Overwriting. Error: {e}")
            # --- End Modification ---

            # If we didn't skip, create the directory (if needed)
            speaker_dir.mkdir(exist_ok=True)

            # Get the audio data and sampling rate
            audio_data = item["audio_path"]["array"]
            sampling_rate = item["audio_path"]["sampling_rate"]
            
            # Write the .wav file
            sf.write(wav_output_path, audio_data, sampling_rate, subtype='PCM_16')
            
            # --- Create and save metadata JSON ---
            metadata = {
                "transcription": item["transcription"],
                "gender": item["gender"],
                "speaker_id": speaker_id,
                "original_split": split
            }
            
            # Write the metadata .json file
            with open(json_output_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=4)
            
        except Exception as e:
            # Log any errors for a specific file and continue
            print(f"Error processing item (speaker_id: {item.get('speaker_id', 'N/A')}): {e}")

print(f"\n--- Export complete! ---")
print(f"All files are saved in: {output_base_dir.resolve()}")
endfile_path = output_base_dir.resolve() / "end.txt"
with open(endfile_path, 'w') as f:
    f.write("Export complete!")
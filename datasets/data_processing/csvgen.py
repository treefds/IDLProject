import os
import csv
import json
from pathlib import Path
from tqdm import tqdm
import sys

def create_training_csv_efficient(base_dir="voxceleb2_wav_export", output_csv="voxceleb_pairs.csv"):
    """
    Efficiently scans the output directory one speaker at a time and streams
    the CSV rows directly to the output file.
    """
    
    print("--- Starting Efficient CSV Generation ---")
    
    base_dir_path = Path(base_dir)
    if not base_dir_path.exists():
        print(f"Error: Base directory '{base_dir_path}' not found.")
        print("Please run the first script to generate the .wav/.json files.")
        return

    # Define the headers
    headers = ["speaker_id", "sample_path", "sample_transcript", "target_transcript"]
    rows_per_speaker = 5
    total_rows_written = 0

    try:
        # 1. Open the output CSV file for writing *before* the loop
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers) # Write the header row first
            
            # We need to find all speaker directories. We can't just glob
            # 'base_dir/*/*' because some splits might not be directories
            # (e.g., the 'end.txt' file from the first script).
            
            split_dirs = [d for d in base_dir_path.iterdir() if d.is_dir()]
            if not split_dirs:
                print(f"Error: No split directories (e.g., 'train', 'test') found in {base_dir_path}.")
                return

            print(f"Found {len(split_dirs)} split(s). Scanning for speakers...")

            # We can't easily use tqdm on the nested generator, so we'll
            # just count speakers as we go.
            speaker_dirs = []
            for split_dir in split_dirs:
                for speaker_dir in split_dir.iterdir():
                    if speaker_dir.is_dir():
                        speaker_dirs.append(speaker_dir)
            
            if not speaker_dirs:
                print("Error: No speaker directories found inside the split directories.")
                return

            print(f"Found {len(speaker_dirs)} total speaker directories. Processing...")

            # 2. Iterate through each speaker directory one by one
            for speaker_dir in tqdm(speaker_dirs, desc="Processing speakers"):
                
                speaker_id = speaker_dir.name
                
                # --- This is the "pick, then check" logic ---
                # We "picked" a speaker. Now we "check" their files.
                
                # This list is temporary and only holds data for *one* speaker
                current_speaker_samples = []
                
                # Find all .json files for *this speaker only*
                json_files = list(speaker_dir.glob("*.json"))

                # 3. Collect all samples for *only* this speaker
                for json_path in json_files:
                    wav_path = json_path.with_suffix(".wav")
                    
                    if not wav_path.exists():
                        # print(f"Warning: Missing {wav_path} for {json_path}. Skipping.")
                        continue
                        
                    try:
                        with open(json_path, 'r', encoding='utf-8') as meta_file:
                            metadata = json.load(meta_file)
                        
                        transcript = metadata.get("transcription")
                        
                        if transcript is not None:
                            # Get the absolute, resolved path
                            abs_wav_path = str(wav_path.resolve())
                            current_speaker_samples.append((abs_wav_path, transcript))
                    
                    except Exception as e:
                        print(f"\nWarning: Error reading {json_path}: {e}")
                
                # 4. Process this speaker's data
                num_samples = len(current_speaker_samples)
                
                # We need at least 2 samples to create a pair
                if num_samples < 2:
                    # print(f"Skipping {speaker_id}, only {num_samples} valid sample(s).")
                    continue
                
                # 5. Generate and *immediately write* the rows
                for i in range(rows_per_speaker):
                    # --- Same pairing logic as before ---
                    sample_index = i % num_samples
                    target_index = (sample_index + 1) % num_samples
                    
                    sample_path, sample_transcript = current_speaker_samples[sample_index]
                    _target_path, target_transcript = current_speaker_samples[target_index]
                    
                    # Create the row
                    row_to_write = [
                        speaker_id,
                        sample_path,
                        sample_transcript,
                        target_transcript
                    ]
                    
                    # Write this single row to the file
                    writer.writerow(row_to_write)
                    total_rows_written += 1
                
                # End of loop for this speaker.
                # 'current_speaker_samples' will be cleared on the next iteration.

        print(f"\n--- CSV file generation complete! ---")
        print(f"Wrote {total_rows_written} total rows to: {Path(output_csv).resolve()}")

    except Exception as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
        # Clean up the (likely incomplete) CSV file if an error occurs
        if os.path.exists(output_csv):
            os.remove(output_csv)
        print(f"Removed incomplete file: {output_csv}")


# --- Main execution ---
if __name__ == "__main__":
    output_directory = "voxceleb2_wav_export"
    csv_filename = "voxceleb_training_data_efficient.csv"
    
    create_training_csv_efficient(output_directory, csv_filename)
import os
import json
import random

# Configuration
DEEPFAKE_ROOT_DIR = "/ocean/projects/cis250230p/shared/data/Voxceleb_Cosyvoice2/outputs"
AUTHENTIC_ROOT_DIR = "/ocean/projects/cis250230p/shared/data/Voxceleb/voxceleb2_wav_export/train"
OUTPUT_FILE = "voxceleb_Deepfakeonly.jsonl"

# Constants
STATIC_PROMPT = "Is the second speaker the same authentic speaker or a deepfake of the first speaker?"
RESPONSE_FAKE = "Fake"
RESPONSE_AUTHENTIC = "Authentic"

def process_deepfake_files(out_f):
    """Processes the CosyVoice2 deepfake outputs."""
    print(f"Scanning Deepfake directory: {DEEPFAKE_ROOT_DIR}...")
    count = 0
    
    for root, dirs, files in os.walk(DEEPFAKE_ROOT_DIR):
        for file in files:
            if file.endswith(".json"):
                file_path = os.path.join(root, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as in_f:
                        data = json.load(in_f)
                        
                        authentic_path = data.get('sample_path')
                        generated_path = data.get('generated_wav_path')
                        
                        if authentic_path and generated_path:
                            new_entry = {
                                "authentic_audio": authentic_path,
                                "unknown_audio": generated_path,
                                "prompt": STATIC_PROMPT,
                                "response": RESPONSE_FAKE
                            }
                            out_f.write(json.dumps(new_entry) + "\n")
                            count += 1
                except Exception as e:
                    print(f"Error processing deepfake file {file_path}: {e}")
    
    print(f"Deepfake processing complete. Added {count} entries.")

def process_authentic_files(out_f):
    """Processes the authentic VoxCeleb files with Randomized Pruning."""
    print(f"Scanning Authentic directory: {AUTHENTIC_ROOT_DIR}...")
    
    # Map to store selected files: { speaker_id: [path1, path2, ...] }
    speaker_map = {}
    total_files_selected = 0
    
    # We walk the tree with randomized pruning to select up to 5 files per speaker
    for root, dirs, files in os.walk(AUTHENTIC_ROOT_DIR):
        rel_path = os.path.relpath(root, AUTHENTIC_ROOT_DIR)
        
        if rel_path == ".":
            continue
            
        path_parts = rel_path.split(os.sep)
        speaker_id = path_parts[0] 
        
        if speaker_id not in speaker_map:
            speaker_map[speaker_id] = []
        
        # Prune if limit reached
        if len(speaker_map[speaker_id]) >= 5:
            dirs[:] = [] 
            continue

        # Randomize Traversal
        if len(path_parts) == 1:
            random.shuffle(dirs)

        random.shuffle(files)
        
        for file in files:
            if file.endswith(".json"):
                if len(speaker_map[speaker_id]) >= 5:
                    dirs[:] = []
                    break
                
                json_path = os.path.join(root, file)
                wav_path = json_path.replace(".json", ".wav")
                
                speaker_map[speaker_id].append(wav_path)
                total_files_selected += 1

    print(f"Indexing complete. Selected {total_files_selected} files across {len(speaker_map)} speakers.")
    
    # Step 2: Generate pairs (ONLY AUTHENTIC/SAME PAIRS)
    entry_count = 0
    
    for spk_id, audio_files in speaker_map.items():
        # We can only make a "Same" pair if we have at least 2 files for this speaker
        if len(audio_files) < 2:
            continue
            
        for audio_path in audio_files:
            # Pick a partner that is NOT the same file as audio_path
            partner_path = random.choice(audio_files)
            while partner_path == audio_path:
                partner_path = random.choice(audio_files)
            
            new_entry = {
                "authentic_audio": audio_path,
                "unknown_audio": partner_path,
                "prompt": STATIC_PROMPT,
                "response": RESPONSE_AUTHENTIC
            }
            out_f.write(json.dumps(new_entry) + "\n")
            entry_count += 1

    print(f"Authentic pairing complete. Added {entry_count} entries.")

if __name__ == "__main__":
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        process_deepfake_files(out_f)
        process_authentic_files(out_f)
    
    print(f"All processing done. Saved to {OUTPUT_FILE}")
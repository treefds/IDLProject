#!/usr/bin/env python3
"""
Data preparation script for audio deepfake detection training.
Converts audio pairs and labels into JSONL format.
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict
import random


# Template prompts for variety
PROMPTS = [
    "Compare these two audio samples. Is the second audio authentic or a deepfake? Are they from the same speaker?",
    "Analyze these audio samples for authenticity and speaker identity.",
    "Is the second audio a deepfake? Are both from the same person?",
    "Perform deepfake detection and speaker verification on these samples.",
    "Compare the two audio files. What can you tell me about their authenticity and speaker identity?",
    "Is this a case of voice cloning? Analyze both samples.",
    "Are these samples from the same person? Is either one fake?",
    "Evaluate the authenticity of the second audio and determine if it's from the same speaker.",
]


def generate_response(is_deepfake: bool, same_speaker: bool, detailed: bool = False) -> str:
    """
    Generate response based on labels.

    Args:
        is_deepfake: Whether the unknown audio is a deepfake
        same_speaker: Whether both audios are from the same speaker
        detailed: Whether to generate detailed response

    Returns:
        str: Generated response text
    """
    if is_deepfake and same_speaker:
        responses = [
            "The second audio is a deepfake. It shows characteristics of synthetic speech generation, including unnatural prosody and spectral artifacts. The deepfake is attempting to clone the same speaker from the reference audio.",
            "After analysis, the second audio is identified as a deepfake with synthesis artifacts. Both samples target the same speaker identity, but the second one is synthetically generated.",
            "Deepfake Detection: POSITIVE. The second audio is a deepfake attempting to mimic the authentic speaker from the first sample. Detection confidence is high based on spectral discontinuities and unnatural phase coherence.",
        ]
    elif is_deepfake and not same_speaker:
        responses = [
            "The second audio is a deepfake and represents a different speaker than the authentic reference. It exhibits synthesis artifacts while targeting a different speaker identity.",
            "Analysis shows the second audio is synthetically generated (deepfake) and from a different speaker. The vocal characteristics differ significantly from the reference.",
            "The second sample is a deepfake attempting to clone a different person than the authentic reference audio. Synthesis indicators include temporal inconsistencies and spectral artifacts.",
        ]
    elif not is_deepfake and same_speaker:
        responses = [
            "Both audio samples are authentic. They are from the same speaker, showing consistent vocal characteristics including pitch range, formant frequencies, and speaking patterns.",
            "The second audio is authentic, not a deepfake. Both samples are from the same speaker with matching biometric voice features and natural speech variability.",
            "Authenticity Assessment: Both authentic. Speaker Identity: Same speaker. The vocal signatures match across multiple acoustic dimensions.",
        ]
    else:  # not deepfake and not same_speaker
        responses = [
            "Both audio samples are authentic. However, they are from different speakers, as evidenced by distinct vocal tract characteristics and speech patterns.",
            "The second audio is authentic. Both samples are genuine recordings, but from different speakers with different vocal characteristics.",
            "Authenticity: Both authentic. Speaker Identity: Different speakers detected based on fundamental frequency patterns and articulatory features.",
        ]

    if detailed:
        # Add technical details
        base = random.choice(responses)
        if is_deepfake:
            details = "\n\nTechnical indicators:\n"
            details += "- " + random.choice([
                "Unnatural pitch contours during voiced segments",
                "Spectral envelope inconsistencies",
                "Artificial periodicity in the pitch track",
                "Missing speaker-specific idiosyncrasies"
            ])
            details += "\n- " + random.choice([
                "Unnatural formant transitions",
                "Phase coherence anomalies",
                "Temporal discontinuities",
                "Neural vocoder artifacts"
            ])
            return base + details
        return base
    else:
        return random.choice(responses)


def create_training_example(
    authentic_path: str,
    unknown_path: str,
    is_deepfake: bool,
    same_speaker: bool,
    detailed: bool = False,
) -> Dict:
    """
    Create a single training example.

    Args:
        authentic_path: Path to authentic audio
        unknown_path: Path to unknown audio
        is_deepfake: Label for deepfake detection
        same_speaker: Label for speaker verification
        detailed: Whether to generate detailed responses

    Returns:
        dict: Training example
    """
    prompt = random.choice(PROMPTS)
    response = generate_response(is_deepfake, same_speaker, detailed)

    return {
        "authentic_audio": authentic_path,
        "unknown_audio": unknown_path,
        "prompt": prompt,
        "response": response,
        "labels": {
            "is_deepfake": is_deepfake,
            "same_speaker": same_speaker,
        }
    }


def prepare_from_pairs_file(pairs_file: str, output_file: str, detailed: bool = False):
    """
    Prepare training data from a pairs file.

    Pairs file format (CSV):
    authentic_path,unknown_path,is_deepfake,same_speaker
    /path/to/auth1.wav,/path/to/fake1.wav,1,1
    /path/to/auth2.wav,/path/to/auth3.wav,0,0

    Args:
        pairs_file: Path to pairs CSV file
        output_file: Path to output JSONL file
        detailed: Whether to generate detailed responses
    """
    import csv

    examples = []

    with open(pairs_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            example = create_training_example(
                authentic_path=row['authentic_path'],
                unknown_path=row['unknown_path'],
                is_deepfake=bool(int(row['is_deepfake'])),
                same_speaker=bool(int(row['same_speaker'])),
                detailed=detailed,
            )
            examples.append(example)

    # Write to JSONL
    with open(output_file, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print(f"Created {len(examples)} training examples")
    print(f"Saved to {output_file}")


def prepare_from_directories(
    authentic_dir: str,
    deepfake_dir: str,
    output_file: str,
    detailed: bool = False,
    max_pairs: int = None,
):
    """
    Prepare training data from directories of audio files.

    Args:
        authentic_dir: Directory containing authentic audio files
        deepfake_dir: Directory containing deepfake audio files
        output_file: Path to output JSONL file
        detailed: Whether to generate detailed responses
        max_pairs: Maximum number of pairs to generate
    """
    authentic_files = sorted(Path(authentic_dir).glob("*.wav"))
    deepfake_files = sorted(Path(deepfake_dir).glob("*.wav"))

    print(f"Found {len(authentic_files)} authentic files")
    print(f"Found {len(deepfake_files)} deepfake files")

    examples = []

    # Generate pairs
    pair_count = 0

    # Type 1: Authentic vs Deepfake (same speaker implied by matching names)
    for auth_file in authentic_files:
        # Look for matching deepfake
        for fake_file in deepfake_files:
            if auth_file.stem in fake_file.stem or fake_file.stem in auth_file.stem:
                example = create_training_example(
                    authentic_path=str(auth_file),
                    unknown_path=str(fake_file),
                    is_deepfake=True,
                    same_speaker=True,
                    detailed=detailed,
                )
                examples.append(example)
                pair_count += 1

                if max_pairs and pair_count >= max_pairs:
                    break

        if max_pairs and pair_count >= max_pairs:
            break

    # Type 2: Authentic vs Authentic (same speaker)
    for i, auth_file1 in enumerate(authentic_files):
        if max_pairs and pair_count >= max_pairs:
            break

        # Find another file from same speaker (if naming convention allows)
        speaker_id = auth_file1.stem.split('_')[0]  # Assumes format: speakerID_sampleID.wav

        for auth_file2 in authentic_files[i+1:]:
            if speaker_id in auth_file2.stem and auth_file1 != auth_file2:
                example = create_training_example(
                    authentic_path=str(auth_file1),
                    unknown_path=str(auth_file2),
                    is_deepfake=False,
                    same_speaker=True,
                    detailed=detailed,
                )
                examples.append(example)
                pair_count += 1
                break

    # Type 3: Authentic vs Authentic (different speakers)
    for i in range(min(len(authentic_files) // 2, max_pairs or 100)):
        if max_pairs and pair_count >= max_pairs:
            break

        auth1, auth2 = random.sample(authentic_files, 2)
        example = create_training_example(
            authentic_path=str(auth1),
            unknown_path=str(auth2),
            is_deepfake=False,
            same_speaker=False,
            detailed=detailed,
        )
        examples.append(example)
        pair_count += 1

    # Shuffle examples
    random.shuffle(examples)

    # Write to JSONL
    with open(output_file, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print(f"Created {len(examples)} training examples")
    print(f"  - Deepfake pairs: ~{sum(1 for e in examples if e['labels']['is_deepfake'])}")
    print(f"  - Authentic pairs: ~{sum(1 for e in examples if not e['labels']['is_deepfake'])}")
    print(f"Saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Prepare training data for multimodal Llama')
    parser.add_argument('--mode', choices=['pairs', 'dirs'], required=True,
                        help='Data preparation mode')
    parser.add_argument('--pairs_file', type=str, help='Path to pairs CSV file (for pairs mode)')
    parser.add_argument('--authentic_dir', type=str, help='Directory with authentic audio (for dirs mode)')
    parser.add_argument('--deepfake_dir', type=str, help='Directory with deepfake audio (for dirs mode)')
    parser.add_argument('--output', type=str, required=True, help='Output JSONL file path')
    parser.add_argument('--detailed', action='store_true', help='Generate detailed responses')
    parser.add_argument('--max_pairs', type=int, help='Maximum number of pairs to generate')

    args = parser.parse_args()

    if args.mode == 'pairs':
        if not args.pairs_file:
            print("Error: --pairs_file required for pairs mode")
            return

        prepare_from_pairs_file(
            pairs_file=args.pairs_file,
            output_file=args.output,
            detailed=args.detailed,
        )

    elif args.mode == 'dirs':
        if not args.authentic_dir or not args.deepfake_dir:
            print("Error: --authentic_dir and --deepfake_dir required for dirs mode")
            return

        prepare_from_directories(
            authentic_dir=args.authentic_dir,
            deepfake_dir=args.deepfake_dir,
            output_file=args.output,
            detailed=args.detailed,
            max_pairs=args.max_pairs,
        )


if __name__ == "__main__":
    main()

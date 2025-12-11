#!/usr/bin/env python3
"""
为音频对生成reasoning chains
使用Qwen模型进行推理
"""

import json
import os
import sglang as sgl
from pathlib import Path
from tqdm import tqdm
import numpy as np


def select_representative_features(features):
    """
    从完整特征中选择最具代表性的特征
    每个domain选1-3个值，保留2位小数
    """
    selected = {}
    
    # Temporal features (选2个)
    if 'temporal' in features:
        t = features['temporal']
        selected['temporal'] = {
            'duration': round(t.get('duration', 0), 2),
            'sampling_frequency': t.get('sampling_frequency', 0)
        }
    
    # Pitch/F0 features (选3个最重要的)
    if 'pitch' in features:
        p = features['pitch']
        selected['pitch'] = {
            'mean': round(p.get('pitch_mean', 0), 2),
            'std': round(p.get('pitch_std', 0), 2),
            'range': round(p.get('pitch_max', 0) - p.get('pitch_min', 0), 2)
        }
    
    # Formant features (F1, F2 mean)
    if 'formant' in features:
        f = features['formant']
        selected['formant'] = {
            'F1_mean': round(f.get('F1', {}).get('mean', 0), 2),
            'F2_mean': round(f.get('F2', {}).get('mean', 0), 2),
            'F3_mean': round(f.get('F3', {}).get('mean', 0), 2)
        }
    
    # Energy/Intensity features (选2个)
    if 'energy' in features:
        e = features['energy']
        selected['energy'] = {
            'mean': round(e.get('intensity_mean', 0), 2),
            'std': round(e.get('intensity_std', 0), 2)
        }
    
    # Silence features (选2个)
    if 'silence_pauses' in features:
        s = features['silence_pauses']
        selected['silence'] = {
            'ratio': round(s.get('silent_frame_ratio', 0), 2),
            'segments': s.get('silent_segments_count', 0)
        }
    
    # Voice quality features (选3个)
    if 'voice_quality' in features:
        v = features['voice_quality']
        selected['voice_quality'] = {
            'jitter': round(v.get('jitter', 0), 4),  # 4位小数因为值很小
            'shimmer': round(v.get('shimmer', 0), 4),
            'hnr_mean': round(v.get('hnr_mean', 0), 2)
        }
    
    return selected


def format_features_for_prompt(features):
    """
    将特征格式化为易读的文本
    """
    lines = []
    
    if 'temporal' in features:
        t = features['temporal']
        lines.append(f"Duration: {t['duration']}s, Sample Rate: {t['sampling_frequency']}Hz")
    
    if 'pitch' in features:
        p = features['pitch']
        lines.append(f"Pitch: mean={p['mean']}Hz, std={p['std']}Hz, range={p['range']}Hz")
    
    if 'formant' in features:
        f = features['formant']
        lines.append(f"Formants: F1={f['F1_mean']}Hz, F2={f['F2_mean']}Hz, F3={f['F3_mean']}Hz")
    
    if 'energy' in features:
        e = features['energy']
        lines.append(f"Energy: mean={e['mean']}dB, std={e['std']}dB")
    
    if 'silence' in features:
        s = features['silence']
        lines.append(f"Silence: {s['ratio']*100:.1f}% of frames, {s['segments']} segments")
    
    if 'voice_quality' in features:
        v = features['voice_quality']
        lines.append(f"Voice Quality: jitter={v['jitter']}, shimmer={v['shimmer']}, HNR={v['hnr_mean']}dB")
    
    return "\n".join(lines)


# Prompt template
REASONING_PROMPT = """You are an expert in audio forensics and deepfake detection. Analyze the following pair of audio samples based on their acoustic features. The first audio is the reference audio you are comparing against. The second audio is an unknown sample. Use the provided ground truth to keep your reasoning consistent with reality.

**Audio 1:**
Label: {label1}
Features:
{features1}

**Audio 2:**
Label: {label2}
Features:
{features2}

**Ground Truth (for training reference, DO NOT contradict):**
- Audio 1 authenticity: {label1}
- Audio 2 authenticity: {label2}
- Speaker relationship: {relationship_truth}

- **Task:** Produce a single, coherent reasoning narrative (no numbered steps) that covers:
  • Key acoustic traits of Audio 1 (pitch, formants, voice quality, prosody)
  • Key acoustic traits of Audio 2
  • Important similarities and differences between the two recordings
  • Assessment of the second audio’s authenticity (genuine vs. deepfake) with evidence
  • Justification of whether the speakers are the same person or different people
  • An explicit acknowledgement that the reasoning aligns with the provided ground truth
- Keep the reasoning faithful to the ground truth, while explaining how the acoustic evidence supports it.
- You MUST PRETEND LIKE you DO NOT KNOW the ground truth labels when analyzing the features, but your final conclusion MUST MATCH the ground truth.

**Final Conclusion (use this exact structure at the end):**
- Speaker 1: [Genuine / Deepfake]
- Speaker 2: [Genuine / Deepfake]
- Speaker Relationship: [Same Speaker / Different Speakers]
- Reasoning: [A shorter rephrasing of your reasoning process in natural language, around 100 words]
"""


@sgl.function
def generate_reasoning_chain(s, pair_data):
    """
    使用sglang生成reasoning chain
    """
    # 提取数据
    wav1 = pair_data['wav1']
    wav2 = pair_data['wav2']
    
    relationship_truth = "Same Speaker" if wav1['speaker_id'] == wav2['speaker_id'] else "Different Speakers"

    # 选择代表性特征
    features1 = select_representative_features(wav1['features'])
    features2 = select_representative_features(wav2['features'])
    
    # 格式化特征
    features1_text = format_features_for_prompt(features1)
    features2_text = format_features_for_prompt(features2)
    
    # 构建prompt
    prompt = REASONING_PROMPT.format(
        speaker1=wav1['speaker_id'],
        label1="Genuine" if not wav1['deepfake'] else "Deepfake",
        features1=features1_text,
        speaker2=wav2['speaker_id'],
        label2="Genuine" if not wav2['deepfake'] else "Deepfake",
        features2=features2_text,
        relationship_truth=relationship_truth
    )
    
    # 生成
    s += sgl.user(prompt)
    s += sgl.assistant(sgl.gen("reasoning", max_tokens=4096, temperature=0.7))


def create_training_format(pair_data, reasoning_chain):
    """
    创建标准LLM训练格式
    """
    wav1 = pair_data['wav1']
    wav2 = pair_data['wav2']
    
    relationship_truth = "Same Speaker" if wav1['speaker_id'] == wav2['speaker_id'] else "Different Speakers"

    # 选择代表性特征
    features1 = select_representative_features(wav1['features'])
    features2 = select_representative_features(wav2['features'])
    
    # 格式化特征
    features1_text = format_features_for_prompt(features1)
    features2_text = format_features_for_prompt(features2)
    
    # 构建训练样本
    training_sample = {
        "id": pair_data['pair_id'],
        "metadata": {
            "split": pair_data['split'],
            "pair_type": pair_data['pair_type'],
            "audio1_path": wav1['path'],
            "audio1_filename": wav1['filename'],
            "audio1_speaker": wav1['speaker_id'],
            "audio1_label": "genuine" if not wav1['deepfake'] else "deepfake",
            "audio2_path": wav2['path'],
            "audio2_filename": wav2['filename'],
            "audio2_speaker": wav2['speaker_id'],
            "audio2_label": "genuine" if not wav2['deepfake'] else "deepfake"
        },
        "messages": [
            {
                "role": "system",
                "content": "You are an expert in audio forensics and deepfake detection."
            },
            {
                "role": "user",
                "content": f"""Analyze the following pair of audio samples based on their acoustic features.

**Audio 1:**
Label: {"Genuine" if not wav1['deepfake'] else "Deepfake"}
Features:
{features1_text}

**Audio 2:**
Label: {"Genuine" if not wav2['deepfake'] else "Deepfake"}
Features:
{features2_text}

**Ground Truth (for training reference, do not contradict):**
- Audio 1 authenticity: {"Genuine" if not wav1['deepfake'] else "Deepfake"}
- Audio 2 authenticity: {"Genuine" if not wav2['deepfake'] else "Deepfake"}
- Speaker relationship: {relationship_truth}

Please provide a detailed step-by-step analysis including feature comparison, speaker verification, and deepfake detection."""
            },
            {
                "role": "assistant",
                "content": reasoning_chain
            }
        ],
        "features": {
            "audio1": features1,
            "audio2": features2
        }
    }
    
    return training_sample


def process_pairs(
    input_file,
    output_file,
    model_path,
    max_pairs=None,
    offset=0,
    shard_index=0,
    num_shards=1,
    resume=False,
    flush_every=10,
):
    """
    处理所有配对并生成reasoning chains（支持分片与流式写入）
    """
    print(f"Processing: {input_file}")
    print(f"Model: {model_path}")
    print(f"Shard: {shard_index}/{num_shards}")
    
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    processed_ids = set()
    mode = 'a' if resume and output_path.exists() else 'w'
    
    if resume and output_path.exists():
        print(f"Resuming from existing file: {output_file}")
        with open(output_path, 'r', encoding='utf-8') as existing:
            for line in existing:
                if line.strip():
                    try:
                        data = json.loads(line)
                        processed_ids.add(data['id'])
                    except json.JSONDecodeError:
                        continue
        print(f"Found {len(processed_ids)} already processed pairs in existing output.")
    
    # 启动sglang runtime
    print("\nStarting sglang runtime...")
    runtime = sgl.Runtime(model_path=model_path)
    sgl.set_default_backend(runtime)
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    matched_count = 0
    
    try:
        with open(input_file, 'r') as f, open(output_path, mode, encoding='utf-8') as out_f:
            buffer = 0
            for idx, line in enumerate(tqdm(f, desc="Generating reasoning chains", unit="pair")):
                if max_pairs is not None and processed_count >= max_pairs:
                    break
                
                if idx % num_shards != shard_index:
                    continue
                
                try:
                    pair = json.loads(line.strip())
                except json.JSONDecodeError:
                    error_count += 1
                    continue
                
                pair_id = pair.get('pair_id')
                if pair_id in processed_ids:
                    skipped_count += 1
                    continue
                
                try:
                    matched_count += 1
                    if matched_count <= offset:
                        skipped_count += 1
                        continue
                    
                    state = generate_reasoning_chain.run(pair_data=pair)
                    reasoning_chain = state["reasoning"]
                    training_sample = create_training_format(pair, reasoning_chain)
                    
                    out_f.write(json.dumps(training_sample, ensure_ascii=False) + '\n')
                    buffer += 1
                    processed_count += 1
                    
                    if buffer >= flush_every:
                        out_f.flush()
                        os.fsync(out_f.fileno())
                        buffer = 0
                except Exception as e:
                    print(f"Error processing pair {pair_id}: {e}")
                    error_count += 1
                    continue
            
            if buffer > 0:
                out_f.flush()
                os.fsync(out_f.fileno())
    finally:
        runtime.shutdown()
    
    print(f"\nShard {shard_index}: processed={processed_count}, skipped={skipped_count}, errors={error_count}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input paired features file')
    parser.add_argument('--output', required=True, help='Output training data file')
    parser.add_argument('--model_path', required=True, help='Path to Qwen model')
    parser.add_argument('--max_pairs', type=int, default=None, help='Max pairs to process (after sharding, for testing)')
    parser.add_argument('--offset', type=int, default=0, help='Number of matching pairs to skip before processing')
    parser.add_argument('--shard_index', type=int, default=0, help='Shard index (0-based)')
    parser.add_argument('--num_shards', type=int, default=1, help='Total number of shards')
    parser.add_argument('--resume', action='store_true', help='Resume from existing output file')
    parser.add_argument('--flush_every', type=int, default=10, help='Flush output to disk every N samples')
    
    args = parser.parse_args()
    
    process_pairs(
        args.input,
        args.output,
        args.model_path,
        max_pairs=args.max_pairs,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        resume=args.resume,
        flush_every=args.flush_every,
    )


if __name__ == '__main__':
    main()


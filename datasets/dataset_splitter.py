
# SOURCE

"""
{
    "id": "train_pair_0000000", 
    "metadata": {
        "split": "train", "pair_type": "bonafide-bonafide", 
        "audio1_path": "/dataset/flac/LA_T_2709262.flac", 
        "audio1_filename": "LA_T_2709262", 
        "audio1_speaker": "LA_0083", 
        "audio1_label": "genuine", 
        "audio2_path": "/dataset/flac/PA_T_0001828.flac", 
        "audio2_filename": "PA_T_0001828", 
        "audio2_speaker": "PA_0081", 
        "audio2_label": "genuine"
    }, 
    "messages": [
        {"role": "system", "content": "You are an expert in audio forensics and deepfake detection."}, 
        {"role": "user", "content": "Analyze the following pair of audio samples based on their acoustic features.\n\n**Audio 1:**\nLabel: Genuine\nFeatures:\nDuration: 2.34s, Sample Rate: 16000Hz\nPitch: mean=129.33Hz, std=23.11Hz, range=69.29Hz\nFormants: F1=803.12Hz, F2=1927.83Hz, F3=3110.87Hz\nEnergy: mean=44.84dB, std=21.0dB\nSilence: 0.0% of frames, 0 segments\nVoice Quality: jitter=0.0162, shimmer=0.0867, HNR=-149.27dB\n\n**Audio 2:**\nLabel: Genuine\nFeatures:\nDuration: 2.7s, Sample Rate: 16000Hz\nPitch: mean=207.81Hz, std=19.44Hz, range=83.29Hz\nFormants: F1=862.59Hz, F2=2024.78Hz, F3=3146.06Hz\nEnergy: mean=49.1dB, std=21.5dB\nSilence: 2.0% of frames, 1 segments\nVoice Quality: jitter=0.0193, shimmer=0.1103, HNR=-137.49dB\n\n**Ground Truth (for training reference, do not contradict):**\n- Audio 1 authenticity: Genuine\n- Audio 2 authenticity: Genuine\n- Speaker relationship: Different Speakers\n\nPlease provide a detailed step-by-step analysis including feature comparison, speaker verification, and deepfake detection."}, 
        {"role": "assistant", "content": "The acoustic analysis of Audio 1 reveals a voice with a relatively low mean pitch of 129.33Hz, which falls within the typical range for adult male speech, and a moderate pitch variability (standard deviation of 23.11Hz), indicating natural vocal fluctuations. The formant structure—F1=803.12Hz, F2=1927.83Hz, F3=3110.87Hz—aligns well with expected values for a male speaker, suggesting a natural vocal tract configuration. The energy profile, with a mean of 44.84dB and standard deviation of 21.0dB, reflects consistent vocal effort without abrupt energy spikes or drops, typical of natural speech. Voice quality metrics show very low jitter (0.0162) and shimmer (0.0867), along with an extremely low HNR of -149.27dB, which, while unusually low, may reflect the recording environment or background noise rather than artificial manipulation, especially given the absence of silence segments and the overall coherence of the signal. The complete lack of silence (0.0% of frames) further supports a continuous, unedited utterance.\n\nAudio 2 presents a markedly different acoustic profile. The mean pitch is significantly higher at 207.81Hz, which is more consistent with a female or younger male speaker, and the pitch variability (std=19.44Hz) is slightly reduced but still within natural ranges. The formants (F1=862.59Hz, F2=2024.78Hz, F3=3146.06Hz) show a slight shift, particularly in F1 and F2, suggesting a different vocal tract morphology or speaking posture, though still within plausible human ranges. The energy is higher (mean=49.1dB) with a comparable standard deviation, indicating stronger vocal output. Notably, Audio 2 contains 2.0% silence across one segment, which, while minor, introduces a brief pause inconsistent with the continuous nature of Audio 1. Voice quality metrics are slightly elevated: jitter=0.0193, shimmer=0.1103, and HNR=-137.49dB—still within the normal range for natural speech, especially considering slight environmental noise or articulatory variation.\n\nComparing the two, the most striking differences are in pitch, formants, and energy levels, which collectively point to distinct vocal characteristics. The pitch difference of over 78Hz is substantial and not typical of minor speaker variation. The formant shifts, particularly the upward movement in F1 and F2, are consistent with a different speaker, possibly female or a higher-pitched male, rather than the same individual. The presence of a brief silence segment in Audio 2 further distinguishes its prosodic structure from the uninterrupted flow of Audio 1. Despite these differences, both recordings exhibit natural voice quality metrics—jitter, shimmer, and HNR values fall within expected ranges for genuine speech—without any signs of artificial artifacts such as unnatural pitch modulation, spectral anomalies, or excessive noise. The absence of deepfake indicators like repeated patterns, inconsistent spectral envelopes, or unnatural energy transitions supports their authenticity.\n\nGiven the ground truth confirms both recordings are genuine and from different speakers, the acoustic evidence aligns perfectly. The pitch and formant disparities are not indicative of manipulation but rather reflect natural speaker differences. The slight increase in jitter and shimmer in Audio 2, along with the minor silence, can be attributed to natural articulatory or environmental variations. The voice quality metrics, though slightly better in Audio 1, do not suggest synthetic origin—especially since deepfakes often exhibit abnormally low jitter or shimmer, or implausibly high HNR. Therefore, the observed metrics are consistent with natural, albeit different, speakers.\n\n- Speaker 1: Genuine  \n- Speaker 2: Genuine  \n- Speaker Relationship: Different Speakers  \n- Confidence: High  \n- Key Reasoning: Acoustic differences in pitch, formants, and prosody are consistent with different speakers; voice quality metrics and lack of synthetic artifacts confirm genuineness, aligning with the ground truth."}
    ], 
    "features": {"audio1": {"temporal": {"duration": 2.34, "sampling_frequency": 16000}, "pitch": {"mean": 129.33, "std": 23.11, "range": 69.29}, "formant": {"F1_mean": 803.12, "F2_mean": 1927.83, "F3_mean": 3110.87}, "energy": {"mean": 44.84, "std": 21.0}, "silence": {"ratio": 0.0, "segments": 0}, "voice_quality": {"jitter": 0.0162, "shimmer": 0.0867, "hnr_mean": -149.27}}, "audio2": {"temporal": {"duration": 2.7, "sampling_frequency": 16000}, "pitch": {"mean": 207.81, "std": 19.44, "range": 83.29}, "formant": {"F1_mean": 862.59, "F2_mean": 2024.78, "F3_mean": 3146.06}, "energy": {"mean": 49.1, "std": 21.5}, "silence": {"ratio": 0.02, "segments": 1}, "voice_quality": {"jitter": 0.0193, "shimmer": 0.1103, "hnr_mean": -137.49}}}}

"""

# TARGET

"""
{
    "authentic_audio": "/ocean/projects/cis250230p/shared/data/ASVspoof2019/PA/PA/ASVspoof2019_PA_train/flac/PA_T_0000001.flac", 
    "unknown_audio": "/ocean/projects/cis250230p/shared/data/ASVspoof2019/PA/PA/ASVspoof2019_PA_eval/flac/PA_E_0064674.flac", 
    "prompt": "The feature of this audio is Pitch mean: 177.34 Hz; Pitch std: 47.81 Hz; F1 mean: 896.60 Hz; F2 mean: 2125.30 Hz; Intensity mean: 63.19 dB; Jitter: 0.03672. Is this audio real or fake?", 
    "response": "Real.", 
    "feature": {"pitch_mean_hz": 177.34, "pitch_std_hz": 47.81, "formant_F1_mean_hz": 896.6, "formant_F2_mean_hz": 2125.3, "intensity_mean_db": 63.19, "jitter": 0.03672}
}
"""


TAG = "eval"

MODE = "nocot"  # shortcot or longcot or nocot

for TAG in ["train", "eval", "dev"]:
    ASV_REASONS_DIR = f"/ocean/projects/cis250230p/rchen13/artifacts/new_reasoning_nogt/{TAG}"
    SAVE_PATH = f"/ocean/projects/cis250230p/rchen13/artifacts/new_reason_chats_zeroshot_plus/{TAG}_pa_nocot.jsonl"

    import os
    assert not os.path.isfile(SAVE_PATH), f"{SAVE_PATH} already exists!"
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    import os
    import json
    from glob import glob
    from tqdm import tqdm

    def format_audio_features(data: dict, default_label="Genuine") -> str:
        """
        Formats a dictionary of audio feature dictionaries into a readable string.
        """
        lines = []

        for idx, (audio_key, features) in enumerate(data.items(), start=1):
            temporal = features.get("temporal", {})
            pitch = features.get("pitch", {})
            formant = features.get("formant", {})
            energy = features.get("energy", {})
            silence = features.get("silence", {})
            voice_quality = features.get("voice_quality", {})

            lines.append(f"**Audio {idx}:**")
            lines.append("Features:")
            lines.append(
                f"Duration: {temporal.get('duration', 'N/A')}s, "
                f"Sample Rate: {temporal.get('sampling_frequency', 'N/A')}Hz"
            )
            lines.append(
                f"Pitch: mean={pitch.get('mean', 'N/A')}Hz, "
                f"std={pitch.get('std', 'N/A')}Hz, "
                f"range={pitch.get('range', 'N/A')}Hz"
            )
            lines.append(
                f"Formants: F1={formant.get('F1_mean', 'N/A')}Hz, "
                f"F2={formant.get('F2_mean', 'N/A')}Hz, "
                f"F3={formant.get('F3_mean', 'N/A')}Hz"
            )
            lines.append(
                f"Energy: mean={energy.get('mean', 'N/A')}dB, "
                f"std={energy.get('std', 'N/A')}dB"
            )
            lines.append(
                f"Silence: {silence.get('ratio', 'N/A') * 100}% of frames, "
                f"{silence.get('segments', 'N/A')} segments"
            )
            lines.append(
                f"Voice Quality: jitter={voice_quality.get('jitter', 'N/A')}, "
                f"shimmer={voice_quality.get('shimmer', 'N/A')}, "
                f"HNR={voice_quality.get('hnr_mean', 'N/A')}dB"
            )
            lines.append("")  # blank line between blocks

        return "\n".join(lines)

    def build_new_obj(obj):

        stuff = obj["messages"][2]["content"].split("- Reasoning:")
        if len(stuff) < 2: 
            print("uhoh")
            return None
        
        if MODE == "shortcot":
            pt1 = stuff[1]
            pt2 = obj["messages"][2]["content"].split("\n- Reasoning:")[0][
                obj["messages"][2]["content"].find("- Speaker 1"):
            ]
        elif MODE == "longcot":
            pt1 = "" # empty
            pt2 = stuff[0]
        elif MODE == "nocot":
            pt1 = ""
            pt2 = obj["messages"][2]["content"].split("\n- Reasoning:")[0][
                obj["messages"][2]["content"].find("- Speaker 1"):
            ]
        else:
            raise ValueError(f"Unknown MODE: {MODE}")

        new_obj = {
            "authentic_audio": obj["metadata"]["audio1_path"],
            "unknown_audio": obj["metadata"]["audio2_path"],
            "prompt": "You are an audio analysis expert, working on deepfake detection. You have listened to two audios. The first audio is known to be authentic. The second audio's identity and authenticity is unknown. "
                        "You have access to their acoustic analysis:\n\n"
                        + format_audio_features(obj["features"])
                        + "\n\n"
                        + "Are the input audio real or fake?\n\n"
                        + "OUTPUT DIRECTLY WITHOUT ANY EXPLANATION. YOU MUST RESPOND IN THE FOLLOWING FORMAT:"
                        + '- Speaker 1: [Genuine or Deepfake]\n- Speaker 2: [Genuine or Deepfake]\n- - Speaker Relationship: [Same Speaker or Different Speakers]',
            "response": (pt1 + '\n' + pt2).strip()
        }
        return new_obj

    fs = open(SAVE_PATH, 'w')
    # fs2 = open(SAVE_PATH2, 'w')

    idx = 0
    authentic_count = 0
    fake_count = 0

    train_set_files = set()
    val_set_files = set()

    train_cnt = 0
    val_cnt = 0

    val_re = []
    val_df = []

    for filename in glob(os.path.join(ASV_REASONS_DIR, "*.jsonl")):
        source_file_path = os.path.join(ASV_REASONS_DIR, filename)
        # read lines
        with open(source_file_path, 'r') as f:
            lines = f.readlines()
        # for each jsonline


        for line in tqdm(lines):
            idx += 1
            obj = json.loads(line)
            new_obj = build_new_obj(obj)
            if new_obj is None:
                continue
            if obj["metadata"]["audio2_label"] == "genuine":
                authentic_count += 1
            else:
                fake_count += 1
            
            fs.write(json.dumps(new_obj) + '\n')
            
            # if idx >= 90 and obj["metadata"]["audio1_filename"] not in train_set_files and obj["metadata"]["audio2_filename"] not in train_set_files:
                
            #     if obj["metadata"]["audio1_label"] == "genuine":
            #         val_re.append(json.dumps(new_obj) + '\n')
            #     else:
            #         val_df.append(json.dumps(new_obj) + '\n')
            #     val_set_files.add(obj["metadata"]["audio2_filename"])
            #     val_set_files.add(obj["metadata"]["audio1_filename"])
            #     val_cnt += 1
            #     idx = 1
            # elif obj["metadata"]["audio1_filename"]  in val_set_files or obj["metadata"]["audio2_filename"] in val_set_files:
            #     idx += 1
            #     if idx >= 3:
            #         if obj["metadata"]["audio1_label"] == "genuine":
            #             val_re.append(json.dumps(new_obj) + '\n')
            #         else:
            #             val_df.append(json.dumps(new_obj) + '\n')
            #         val_set_files.add(obj["metadata"]["audio2_filename"])
            #         val_set_files.add(obj["metadata"]["audio1_filename"])
            #         val_cnt += 1
            # else:

            #     fs.write(json.dumps(new_obj) + '\n')
            #     idx += 1
            #     train_set_files.add(obj["metadata"]["audio2_filename"])
            #     train_set_files.add(obj["metadata"]["audio1_filename"])
            #     train_cnt += 1

    fs.close()

    # print(f"Length: val re: {len(val_re)}, df: {len(val_df)}")
    # length = min(len(val_df), len(val_re))
    # val_re = val_re[:length]
    # val_df = val_df[:length]
    # for re, df in zip(val_re, val_df):
    #     fs2.write(re)
    #     fs2.write(df)



    # fs2.close()
    print(f"Authentic: {authentic_count}, Fake: {fake_count}")

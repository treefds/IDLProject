"""
Do inference using Qwen Audio on our dataset.

data we're using: 


"""
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation import GenerationConfig
import librosa
from io import BytesIO
from urllib.request import urlopen
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor
from tqdm import tqdm

import torch
import json
torch.manual_seed(1234)
import os
from torch.utils.data import Dataset, DataLoader

from pathlib import Path

processor = AutoProcessor.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct")# .to("cuda")
model = Qwen2AudioForConditionalGeneration.from_pretrained("Qwen/Qwen2-Audio-7B-Instruct", device_map="cuda")

class AudioDeepfakeDataset(Dataset):
    """
    Dataset for audio deepfake detection and speaker recognition.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_seq_len: int = 512,
        max_audio_len: float = 5.0,
        sampling_rate: int = 16000,
        num_audio: int = 1,  # 1 = only unknown_audio, 2 = both audios
        deepfake_only: bool = True,  # True = deepfake detection, False = full task
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.sampling_rate = sampling_rate
        self.max_audio_samples = int(max_audio_len * sampling_rate)
        self.corrupted_count = 0
        self.num_audio = num_audio
        self.deepfake_only = deepfake_only

        # Load data
        print(f"Loading data from {data_path}")
        print(f"  num_audio: {num_audio}, deepfake_only: {deepfake_only}")
        self.data = []
        with open(data_path, 'r') as f:
            for line in f:
                self.data.append(json.loads(line))
        print(f"Loaded {len(self.data)} examples")

    def __len__(self):
        return len(self.data)



    def __getitem__(self, idx):
        # Try multiple indices to skip corrupted files
        max_attempts = 100
        for attempt in range(max_attempts):
            actual_idx = (idx + attempt) % len(self.data)
            item = self.data[actual_idx]

            try:
                # Load audio file(s)
                audio_path = item['authentic_audio']

                # Load second audio if num_audio == 2
                if self.num_audio == 2:
                    audio_path_2 = item['unknown_audio']
                else:
                    # Placeholder zeros for single audio mode
                    raise NotImplementedError("num_audio=1 mode is not implemented in this version.")
                

                # Format text based on mode
                prompt = item['prompt']
                response = item['response']


                #processing
                prompt += "\n\nYOU MUST RESPOND ALL QUESTIONS. DO NOT SAY UNKNOWN! DO NOT SAY UNKNOWN! DO NOT SAY UNKNOWN! only say Genuine or Deepfake; say Different Speakers or Same Speaker."
                # For deepfake_only mode, we might want to simplify the prompt/response
                # For now, use the original prompt/response from data
                aud_list = [
                    {"role": "user", "content": [
                        {"type": "audio", "audio_url": audio_path},
                    ]},
                    {"role": "user", "content": [
                        {"type": "audio", "audio_url": audio_path_2},
                        {"type": "text", "text": prompt},
                    ]}
                ]


                return {
                    'audio_path': audio_path,
                    'audio_path_2': audio_path_2,
                    'aud_list': aud_list,
                    'response': response,
                }
            except Exception as e:
                self.corrupted_count += 1
                continue

        raise RuntimeError(f"Failed to load data after {max_attempts} attempts starting from index {idx}")


def collate_fn(batch):
    """Custom collate function for batching."""
    return {
        'audio_path': [item['audio_path'] for item in batch],
        'audio_path_2': [item['audio_path_2'] for item in batch],
        'aud_list': [item['aud_list'] for item in batch],
        'response': [item['response'] for item in batch],
    }


def run_inference_on_dataset(data_path: str, batch_size: int = 2):
    dataset = AudioDeepfakeDataset(
        data_path=data_path,
        tokenizer=None,
        max_seq_len=512,
        max_audio_len=5.0,
        sampling_rate=16000,
        num_audio=2,
        deepfake_only=True,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    predictions = []
    total = 0
    correct = 0

    real_correct = 0
    real_total = 0
    fake_correct = 0
    fake_total = 0

    speaker_correct = 0
    speaker_total = 0
    speaker_same_correct = 0
    speaker_same_total = 0
    speaker_diff_correct = 0
    speaker_diff_total = 0


    progress_bar = tqdm(dataloader, desc="Evaluating", mininterval=3.0)
    for i_prog, batch in enumerate(progress_bar):
        aud_list_batch = batch['aud_list']
        gt_responses = batch['response']
        responses = []
        
        # use inference
        # aud_list_batch is a list of chat conversations
        text = [processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False) for conversation in aud_list_batch]

        audios = []
        for conversation in aud_list_batch:
            for message in conversation:
                if isinstance(message["content"], list):
                    for ele in message["content"]:
                        if ele["type"] == "audio":
                            audios.append(
                                librosa.load(
                                    BytesIO(urlopen("file://" + ele['audio_url']).read()), 
                                    sr=processor.feature_extractor.sampling_rate)[0]
                            )

        inputs = processor(text=text, audio=audios, return_tensors="pt", padding=True)
        inputs['input_ids'] = inputs['input_ids'].to("cuda")
        for k in inputs:
            if isinstance(inputs[k], torch.Tensor):
                inputs[k] = inputs[k].to("cuda")
        inputs.input_ids = inputs.input_ids.to("cuda")

        generate_ids = model.generate(**inputs, max_length=2000)
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]

        responses = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)








        for i in range(len(responses)):
            # print(f"Response for audio {batch['audio_path'][i]} and {batch['audio_path_2'][i]}: {responses[i]}")
        
            gen_text = responses[i].lower()
            gt_response = gt_responses[i].lower()

            # Determine ground truth label
            gt_is_fake = 'speaker 2: deepfake' in gt_response

            # Determine predicted label
            if 'speaker 2: deepfake' in gen_text:
                pred_is_fake = True
            elif 'speaker 2: genuine' in gen_text:
                pred_is_fake = False
            else:
                pred_is_fake = None

            # Determine ground truth for speaker relationship
            gt_speaker_relation = 'speaker relationship: different speakers' in gt_response
            if 'speaker relationship: different speakers' in gen_text:
                pred_speaker_relation = True
            elif 'speaker relationship: same speakers' in gen_text:
                pred_speaker_relation = False
            else:
                pred_speaker_relation = None

            if i % 5 == 0:
                print(f"[Fake: {int(gt_is_fake)}/{pred_is_fake}][Diff: {int(gt_speaker_relation)}/{pred_speaker_relation}][Sampled response]", gen_text)

            # Update metrics
            total += 1
            if gt_is_fake == pred_is_fake:
                correct += 1

            if gt_is_fake:
                fake_total += 1
                if pred_is_fake is True:
                    fake_correct += 1
            else:
                real_total += 1
                if pred_is_fake is False:
                    real_correct += 1
            
            # update speaker relationship metrics
            speaker_total += 1
            if gt_speaker_relation == pred_speaker_relation:
                speaker_correct += 1
            if gt_speaker_relation:
                speaker_diff_total += 1
                if pred_speaker_relation is True:
                    speaker_diff_correct += 1
            else:
                speaker_same_total += 1
                if pred_speaker_relation is False:
                    speaker_same_correct += 1
            
            # append to predictions
            predictions.append([i_prog * len(batch) + i, gt_is_fake, pred_is_fake, gt_speaker_relation, pred_speaker_relation])

        progress_bar.set_postfix({'loss': f"racc {real_correct / real_total if real_total > 0 else 0:.3f} | facc {fake_correct / fake_total if fake_total > 0 else 0:.3f} | sacc {speaker_correct / speaker_total if speaker_total > 0 else 0:.3f} | ssacc {speaker_same_correct / speaker_same_total if speaker_same_total > 0 else 0:.3f} | sdacc {speaker_diff_correct / speaker_diff_total if speaker_diff_total > 0 else 0:.3f}"})

        if i_prog >= 1000 / batch_size:
            break 
    
    acc = correct / total if total > 0 else 0

    return {
        'acc': acc,
        'real_acc': real_correct / real_total if real_total > 0 else 0,
        'fake_acc': fake_correct / fake_total if fake_total > 0 else 0,
        'real_total': real_total,
        'fake_total': fake_total,
        'speaker_acc': speaker_correct / speaker_total if speaker_total > 0 else 0,
        'speaker_total': speaker_total,
        'speaker_same_acc': speaker_same_correct / speaker_same_total if speaker_same_total > 0 else 0,
        'speaker_same_total': speaker_same_total,
        'speaker_diff_acc': speaker_diff_correct / speaker_diff_total if speaker_diff_total > 0 else 0,
        'speaker_diff_total': speaker_diff_total,
        'predictions': predictions,
    }


if __name__ == "__main__":
    data_path = "/ocean/projects/cis250230p/rchen13/artifacts/vox_reason_chats_shortcot/dev_pa_ourgen_cot.jsonl"  # Update with your dataset path
    save_predictions = "/ocean/projects/cis250230p/rchen13/explogs/predictions/asv_qwenaudio_honban.jsonl"  # Update with your desired save path


    results = run_inference_on_dataset(data_path, batch_size=8)
    
    pred_path = Path(save_predictions)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    # append to file, don't pretty print
    with open(pred_path, 'a') as f:
        f.write(json.dumps(results, ensure_ascii=False))
        f.write('\n')
    print(f"  Saved predictions to {pred_path}")

import torch
from torch import nn


from typing import Literal, Tuple, Optional
import os
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset 
from torch.nn.utils.rnn import pad_sequence
import torchaudio

from glob import glob

import json


class COTDataset(Dataset):
    def __init__(self, tokenizer, features_dir : str, subset=1):
        """
        - features_dir (str): The paired features shards dir.
        """

        self.tokenizer = tokenizer

        all_features_dir = glob(os.path.join(features_dir, "*.jsonl"))
        # all_features_dir = [features_dir]

        self.all_features = []
        self.sample_rate = 16000

        for paired_features_path in all_features_dir:
            with open(paired_features_path, 'r') as f:
                lines = f.readlines()
            self.all_features.extend([
                json.loads(line) for line in lines if line.strip()
            ])
        
        if subset < 1:
            self.all_features = self.all_features[:int(len(self.all_features) * subset)]
    
    def __len__(self):
        return len(self.all_features)
    
    def __getitem__(self, index):
        """
        Returns: (target_features, target_rationales, audio_s1, audio_s2, labels)
        """
        # target_features: [B, feat_dim]
        # target_rationales: list[B, *] where each is a string (!)
        # audio_s1: [B, seqlen_s1]
        # audio_s2: [B, seqlen_s2]
        # labels: [B, ]  in {0, 1} where 0=authentic, 1=fake
        
        features = self.all_features[index]
        label = features["metadata"]["pair_type"].split()[-1] != "bonafide"
        label = torch.tensor(label, dtype=torch.long)

        # rationale = target = output
        assert features["messages"][-1]['role'] == "assistant"
        target_rationale = features["messages"][-1]['content']

        audio_s1_path = features["metadata"]["audio1_path"]
        audio_s2_path = features["metadata"]["audio2_path"]

        audio_s1, sr = torchaudio.load(audio_s1_path)
        if audio_s1.shape[0] > 1:
            audio_s1 = audio_s1.mean(0, keepdim=True)
        audio_s1 = torchaudio.functional.resample(audio_s1, sr, self.sample_rate)

        audio_s2, sr = torchaudio.load(audio_s2_path)
        if audio_s2.shape[0] > 1:
            audio_s2 = audio_s2.mean(0, keepdim=True)
        audio_s2 = torchaudio.functional.resample(audio_s2, sr, self.sample_rate)

        target_feature = None
        return target_feature, target_rationale, audio_s1, audio_s2, label        

    def collate_fn(self, batch):
        """
        batch: list of tuples
            (target_feature, target_rationale, audio_s1, audio_s2, label)
        """

        target_features, rationales, audios_s1, audios_s2, labels = zip(*batch)

        # --- 1. Collate target features ---
        # If they are None, keep None. If they become tensors later, stack them.
        if target_features[0] is None:
            batch_target_features = None
        else:
            batch_target_features = torch.stack(target_features, dim=0)

        # --- 2. Collate rationales (strings) ---
        batch_rationales = list(rationales)

        # --- 3. Collate audio (pad to max length in batch) ---
        # audios are each [1, T]; pad_sequence works on list of tensors shaped [T] or [channels, T]
        # so we transpose to [T, 1], pad, then transpose back
        
        # audio_s1
        audios_s1_t = [a.T for a in audios_s1]  # [T, 1]
        padded_s1 = pad_sequence(audios_s1_t, batch_first=True)  # [B, max_T, 1]
        padded_s1 = padded_s1.transpose(1, 2)  # back to [B, 1, max_T]
        padded_s1.squeeze_(dim=1)

        # audio_s2
        audios_s2_t = [a.T for a in audios_s2]
        padded_s2 = pad_sequence(audios_s2_t, batch_first=True)
        padded_s2 = padded_s2.transpose(1, 2)  # [B, 1, max_T]
        padded_s2.squeeze_(dim=1)

        # --- 4. Labels ---
        batch_labels = torch.stack(labels, dim=0)

        return (
            batch_target_features,  # None or [B, feat_dim]
            batch_rationales,       # list[str]
            padded_s1,              # [B, 1, max_len_s1]
            padded_s2,              # [B, 1, max_len_s2]
            batch_labels            # [B]
        )



            
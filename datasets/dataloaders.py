import torch
from torch import nn


from typing import Literal, Tuple, Optional
import os
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import Dataset 
from torch.nn.utils.rnn import pad_sequence

from glob import glob

import json


# class COTDataset(Dataset):
#     def __init__(self, features_dir : str):
#         """
#         - features_dir (str): The paired features shards dir.
#         """

#         glob(os.path.join(features_dir, "*.jsonl"))

#         with open(paired_features_path, 'r') as f:
#             lines = f.readlines()
#         self.all_features = [
#             json.loads(line) for line in lines if line.strip()
#         ]


        
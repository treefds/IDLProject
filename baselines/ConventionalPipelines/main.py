# pip install torch torchaudio transformers accelerate
import torch
import torch.nn as nn
import torchaudio
from transformers import AutoProcessor, Wav2Vec2Model

PRETRAINED = "facebook/wav2vec2-large-xlsr-53"   # 317M params, 1024-d features
TARGET_SR  = 16000
NUM_CLASSES = 2  # bona-fide vs spoof

# ---------- Dataset ----------
class WaveDataset(torch.utils.data.Dataset):
    def __init__(self, wav_paths, labels, target_sr=TARGET_SR):
        self.paths = wav_paths
        self.labels = labels
        self.resamplers = {}   # cache per original SR
        self.target_sr = target_sr

    def _resample(self, wav, sr):
        if sr == self.target_sr: 
            return wav
        if sr not in self.resamplers:
            self.resamplers[sr] = torchaudio.transforms.Resample(sr, self.target_sr)
        return self.resamplers[sr](wav)

    def __getitem__(self, i):
        wav, sr = torchaudio.load(self.paths[i])  # [C, T]
        wav = torch.mean(wav, dim=0, keepdim=True)  # mono
        wav = self._resample(wav, sr)              # [1, T@16k]
        return wav.squeeze(0), self.labels[i]      # ([T], int)

    def __len__(self):
        return len(self.paths)

# ---------- Collate (padding + masks via HF processor) ----------
processor = AutoProcessor.from_pretrained(PRETRAINED)
def collate(batch):
    waves, labels = zip(*batch)                   # tuple of 1-D tensors
    inputs = processor(
        list(w.detach().cpu().numpy() for w in waves),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True
    )
    return inputs.input_values, inputs.attention_mask, torch.tensor(labels, dtype=torch.long)

# ---------- Model: Wav2Vec2 XLSR + GF back end ----------
class Wav2VecXLSR_GF(nn.Module):
    """
    Front end: wav2vec2-large-xlsr-53 (outputs [B, T', 1024])
    Back end (GF): FC(1024->128) -> ReLU -> GlobalAvgPool(time, mask-aware) -> FC(128->num_classes)
    """
    def __init__(self, num_classes=NUM_CLASSES, pretrained=PRETRAINED,
                 freeze_feature_extractor=False, freeze_backbone=False, proj_dim=128):
        super().__init__()
        self.wav2vec = Wav2Vec2Model.from_pretrained(pretrained)

        if freeze_feature_extractor:
            for p in self.wav2vec.feature_extractor.parameters():
                p.requires_grad = False
        if freeze_backbone:
            for p in self.wav2vec.parameters():
                p.requires_grad = False

        hid = self.wav2vec.config.hidden_size  # 1024 for XLSR-53
        self.fc1 = nn.Linear(hid, proj_dim)
        self.act = nn.ReLU(inplace=True)
        self.fc_out = nn.Linear(proj_dim, num_classes)

    @staticmethod
    def masked_avgpool(x, attn_mask):
        """
        x: [B, T, D]; attn_mask: [B, T] where 1=valid, 0=pad
        returns [B, D] (mean over valid frames)
        """
        mask = attn_mask.unsqueeze(-1).type_as(x)            # [B, T, 1]
        x = x * mask
        lengths = mask.sum(dim=1).clamp(min=1.0)             # [B, 1]
        return x.sum(dim=1) / lengths

    def forward(self, input_values, attention_mask):
        # Wav2Vec2 front end
        feats = self.wav2vec(input_values=input_values, attention_mask=attention_mask).last_hidden_state  # [B, T', 1024]
        # GF back end
        x = self.fc1(feats)                   # [B, T', 128]
        x = self.act(x)
        x = self.masked_avgpool(x, attention_mask)  # [B, 128]
        logits = self.fc_out(x)               # [B, num_classes]
        return logits

# ---------- Example usage ----------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # TODO: fill with your data
    wav_paths = ["path/to/file1.wav", "path/to/file2.wav"]  # 16 kHz recommended; any SR is OK (auto-resampled)
    labels = [0, 1]  # 0=bona-fide, 1=spoof

    ds = WaveDataset(wav_paths, labels)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate)

    model = Wav2VecXLSR_GF(num_classes=NUM_CLASSES, freeze_feature_extractor=False, freeze_backbone=False).to(device)
    optim = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for input_values, attn_mask, y in loader:
        input_values = input_values.to(device)
        attn_mask   = attn_mask.to(device)
        y = y.to(device)

        optim.zero_grad()
        logits = model(input_values, attn_mask)
        loss = criterion(logits, y)
        loss.backward()
        optim.step()

        print("loss:", float(loss))

    # Inference (logit -> score or probability)
    model.eval()
    with torch.no_grad():
        for input_values, attn_mask, _ in loader:
            probs = torch.softmax(model(input_values.to(device), attn_mask.to(device)), dim=-1)
            print("probs:", probs.cpu())

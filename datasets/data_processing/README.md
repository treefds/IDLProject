
- **`for.py`**: Implementation for the Fake or Real (FoR) dataset
- **`asvspoof.py`**: Implementation for the ASVspoof 2019 dataset


Process ASVspoof dataset with advanced features:

```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_key
```

```bash
python main.py \
    --dataset asvspoof \
    --output-dir ./datasets \
    --enable-pitch \
    --enable-phase \
    --enable-cqt \
    --device cuda
```

Output Format:

```json
{
  "audio_path": "LA/ASVspoof2019_LA_train/flac/LA_T_0000001.flac",
  "features": {
    "mfcc_1_mean": 0.123,
    "mfcc_1_std": 0.456,
    "mel_patch_energy_mean": 0.789,
    "silence_ratio": 0.234,
    "silence_count": 5.0,
    "silence_mean_duration": 0.123,
    "energy_mean": 0.456,
    "energy_std": 0.789,
    "energy_slope": 0.012,
    "energy_peak_count": 3.0,
    "spectral_entropy_mean": 0.345,
    "spectral_flatness_mean": 0.678
  }
}
```
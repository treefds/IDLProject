# Multimodal Llama for Audio Deepfake Detection

这个实现为Llama添加了语音模态功能，用于deepfake检测和speaker识别任务。

## 架构概述

```
音频1 (Authentic) ──┐
                   ├──> Whisper Encoder ──> Linear Projection ──┐
音频2 (Unknown)   ──┘                                           ├──> Concat ──> Llama Transformer ──> 文本输出
                                                                 │
文本Prompt ────────────────────────────────────────────────────┘
```

### 关键特性

- **双音频输入**: 接受authentic和unknown两个音频
- **Whisper编码**: 使用预训练Whisper提取音频特征
- **简单线性投影**: whisper_dim (1024) -> llama_dim (4096)
- **冻结训练**: 仅训练projection层，Whisper和Llama保持冻结
- **高效**: 只需训练约400万参数（projection layer）

## 文件结构

```
llama/
├── audio_encoder.py          # Whisper + Projection
├── multimodal_model.py       # 多模态Llama模型
├── model.py                  # 修改后的Transformer（支持prefix embeddings）
train_multimodal.py           # 训练脚本
inference_multimodal.py       # 推理脚本
data/
└── example_train_data.jsonl  # 数据格式样例
```

## 数据格式

训练数据应为JSONL格式，每行一个JSON对象：

```jsonl
{
  "authentic_audio": "/path/to/authentic_speaker1.wav",
  "unknown_audio": "/path/to/deepfake_speaker1.wav",
  "prompt": "Compare these two audio samples. Is the second audio authentic or a deepfake?",
  "response": "The second audio is a deepfake. It shows synthesis artifacts..."
}
```

### 数据准备示例

1. **Deepfake检测** - unknown是deepfake
```json
{
  "authentic_audio": "data/authentic/speaker001_real.wav",
  "unknown_audio": "data/deepfake/speaker001_fake.wav",
  "prompt": "Is the second audio a deepfake?",
  "response": "Yes, the second audio is a deepfake with clear synthesis artifacts."
}
```

2. **Speaker验证** - 相同speaker
```json
{
  "authentic_audio": "data/authentic/speaker002_sample1.wav",
  "unknown_audio": "data/authentic/speaker002_sample2.wav",
  "prompt": "Are these from the same speaker?",
  "response": "Yes, both samples are from the same speaker with matching vocal characteristics."
}
```

3. **组合任务** - 不同speaker + deepfake
```json
{
  "authentic_audio": "data/authentic/speaker003.wav",
  "unknown_audio": "data/deepfake/speaker004_fake.wav",
  "prompt": "Analyze authenticity and speaker identity.",
  "response": "The second audio is a deepfake attempting to clone a different speaker."
}
```

## 安装依赖

```bash
# 基础依赖（已有）
pip install torch fairscale fire sentencepiece

# 新增依赖
pip install transformers librosa
```

## 训练

### 准备Llama模型

确保你已经下载了Llama 8B模型：
```
llama_models/
├── 8B/
│   ├── consolidated.00.pth
│   └── params.json
└── tokenizer.model
```

### 运行训练

```bash
python train_multimodal.py \
  --train_data data/train.jsonl \
  --llama_dir llama_models/8B \
  --tokenizer_path llama_models/tokenizer.model \
  --whisper_model openai/whisper-medium \
  --output_dir checkpoints/multimodal \
  --batch_size 4 \
  --num_epochs 3 \
  --lr 1e-3 \
  --max_seq_len 512
```

### 训练参数说明

- `--train_data`: JSONL格式的训练数据
- `--llama_dir`: Llama模型目录（包含consolidated.00.pth和params.json）
- `--tokenizer_path`: tokenizer.model路径
- `--whisper_model`: Whisper模型名称
  - `openai/whisper-base`: 512维，最快
  - `openai/whisper-medium`: 1024维，推荐
  - `openai/whisper-large-v3`: 1280维，最强
- `--batch_size`: 根据GPU显存调整（建议2-8）
- `--lr`: 学习率（projection layer用1e-3效果好）
- `--max_seq_len`: 最大序列长度

### 显存需求估算

使用Llama 8B + Whisper Medium + batch_size=4:
- **训练**: ~24GB GPU显存
- **推理**: ~12GB GPU显存

如果显存不足：
- 减小batch_size到2或1
- 使用whisper-base代替whisper-medium
- 使用gradient checkpointing（需要修改代码）

## 推理

```bash
python inference_multimodal.py \
  --audio1 data/test/authentic_001.wav \
  --audio2 data/test/unknown_001.wav \
  --prompt "Is the second audio a deepfake? Are they from the same speaker?" \
  --llama_dir llama_models/8B \
  --tokenizer_path llama_models/tokenizer.model \
  --checkpoint checkpoints/multimodal/checkpoint_epoch_3.pt \
  --whisper_model openai/whisper-medium \
  --max_gen_len 256 \
  --temperature 0.0
```

### 推理参数

- `--temperature 0.0`: Greedy decoding，输出确定
- `--temperature 0.7`: 随机采样，输出多样
- `--top_p`: Nucleus sampling参数（配合temperature>0使用）

## 训练策略建议

### Stage 1: Projection Only (当前实现)
```
✓ 冻结Whisper
✓ 冻结Llama
✓ 只训练Projection layer
- 学习率: 1e-3
- Epochs: 3-5
- 目标: 学习audio-to-text对齐
```

### Stage 2: LoRA微调 (可选，需额外实现)
```
✓ 冻结Whisper
✓ Llama + LoRA adapters
✓ 训练Projection + LoRA
- 学习率: 1e-4
- Epochs: 2-3
- 目标: 提升生成质量
```

### Stage 3: 端到端微调 (可选)
```
✓ 解冻Whisper encoder
✓ 解冻Llama
- 学习率: 1e-5
- Epochs: 1-2
- 目标: 最优性能
```

## 数据集建议

### 公开数据集

1. **ASVspoof 2019/2021**
   - Deepfake检测标准数据集
   - 包含TTS和VC生成的假音频

2. **FakeAVCeleb**
   - 视频+音频deepfake
   - 可提取音频部分

3. **VoxCeleb1/2**
   - Speaker识别数据集
   - 可用于生成同speaker不同样本的配对

### 数据增强

- 混合真实+deepfake样本
- 不同deepfake算法（TTS, VC, GAN）
- 多种噪声和信道条件
- 多语言样本

## 性能优化技巧

1. **减少音频长度**: Whisper输出序列很长，截取前N秒
2. **Gradient Accumulation**: 模拟大batch_size
3. **混合精度训练**: 已在训练脚本中启用
4. **缓存音频特征**: 预处理音频并保存特征

## 常见问题

### Q: 训练loss不下降？
A: 检查：
- Learning rate是否太小（试试1e-3）
- 数据格式是否正确
- Projection layer是否真的在训练（检查requires_grad）

### Q: 显存不足？
A:
- 减小batch_size
- 减小max_seq_len
- 使用更小的Whisper模型

### Q: 生成结果不好？
A:
- 增加训练数据
- 训练更多epochs
- 检查数据质量
- 尝试Stage 2 LoRA微调

### Q: 音频太长？
A: 在AudioEncoder.encode_audio()中添加音频截断：
```python
audio = audio[:16000 * 10]  # 只取前10秒
```

## 扩展方向

1. **多任务学习**: 同时训练deepfake检测、speaker识别、情感识别
2. **跨模态检索**: 给定音频查询相似音频
3. **音频描述**: 生成音频的详细描述
4. **对话系统**: 根据语音特征调整回复风格

## 引用

如果使用了相关工作，请引用：
- Llama 2: https://github.com/facebookresearch/llama
- Whisper: https://github.com/openai/whisper
- ASVspoof: https://www.asvspoof.org/

## License

遵循Llama 2 Community License Agreement


<div align="center" style="font-size: 16pt; font-weight: bold;">Rethinking Small-Scale Language Models for Efficient Deepfake Audio Detection with Feature-Guided Reasoning</div>

<div align="center" style="padding: 10pt 0 10pt 0; font-weight: bold">Pengyu Chang, Runkun Chen, Yixiong Fang, Yuante Li</div>
<div align="center" style="font-style: italic;">(In alphabetical order)</div>
<div align="center" style="padding: 6pt 20pt 30pt 20pt">Final Project for 11-785 Introduction to Deep Learning </div>

<div align="center" style="padding: 0pt 30pt 30pt 20pt">
<div style="font-weight: bold">Abstract</div>
<p>
Detecting synthetic and impersonated speech ("deepfakes") has become increasingly difficult as evolving speech synthesis methods achieve near-human realism.
In this work, we propose a Audio–Large Language Model (ALLM) pipeline designed to verify speaker identities and detect deepfake attacks.
Our approach combines a pretrained audio encoder and LLM with a trained-from-scratch projector, while introducing structured acoustic evidence, or textual representation of acoustic attributes (e.g., pitch, formants, energy) as part of the input. 
Our method enabled the model to reason over acoustic evidence before classification, improving its reliability and accuracy.
We also created a novel dataset to support the training process. 
We benchmarked our method against existing ALLM model, achieving better performance when using CoT.
Extensive experiments are conducted to demonstrate the effectiveness and limitations of our method.
</div>

---
This repository contains the source code for our 11-785 final project. \
Due to time limitation, the code has not been cleaned up yet.

#### Important files

- `train_multimodal_hf.py` for training
- `inference_multimodal.py` for inference
- `qwen_audio_inference.py` for baseline
- `gen_new_reasoning.py` for generating CoT

Some files related to dataset generation is not present on the repo.

#### Acknowledgement

We have used the following open source projects (among others) to build our project.

- [Llama2](https://github.com/meta-llama/llama)
- [WavLM](https://huggingface.co/microsoft/wavlm-base-plus)
- [QFormer](https://github.com/ViTAE-Transformer/QFormer)
- [Qwen2-Audio-Instruct](https://github.com/QwenLM/Qwen2-Audio)
- The ASVSpoof2019 dataset
- The VoxCeleb2 dataset

Finally, we would like to thank the IDL Instructor and our Project Advisor. This project would not be possible without your advice and help!

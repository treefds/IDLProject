#!/usr/bin/env python3
"""
Inference script for multimodal Llama with dual audio inputs.
"""

import os
import json
import torch
from pathlib import Path
import argparse

from llama import Tokenizer
from llama.model import Transformer, ModelArgs
from llama.multimodal_model import MultimodalLlama


def main():
    parser = argparse.ArgumentParser(description='Inference for multimodal Llama')
    parser.add_argument('--audio1', type=str, required=True, help='Path to authentic audio')
    parser.add_argument('--audio2', type=str, required=True, help='Path to unknown audio')
    parser.add_argument('--prompt', type=str, required=True, help='Text prompt')
    parser.add_argument('--llama_dir', type=str, required=True, help='Path to Llama model directory')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to tokenizer model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained checkpoint')
    parser.add_argument('--whisper_model', type=str, default='openai/whisper-medium', help='Whisper model name')
    parser.add_argument('--max_gen_len', type=int, default=256, help='Maximum generation length')
    parser.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature (0=greedy)')
    parser.add_argument('--top_p', type=float, default=0.9, help='Nucleus sampling threshold')

    args = parser.parse_args()

    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = Tokenizer(model_path=args.tokenizer_path)

    # Load Llama model
    print("Loading Llama model...")
    with open(Path(args.llama_dir) / "params.json", "r") as f:
        params = json.loads(f.read())

    model_args: ModelArgs = ModelArgs(
        max_seq_len=2048,
        max_batch_size=1,
        **params,
    )
    model_args.vocab_size = tokenizer.n_words

    llama_model = Transformer(model_args)
    checkpoint_llama = torch.load(
        Path(args.llama_dir) / "consolidated.00.pth",
        map_location="cpu"
    )
    llama_model.load_state_dict(checkpoint_llama, strict=False)

    # Create multimodal model
    print("Creating multimodal model...")
    model = MultimodalLlama(
        llama_model=llama_model,
        whisper_model=args.whisper_model,
        freeze_llama=True,
        freeze_whisper=True,
    )

    # Load trained checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Prepare prompt
    prompt_text = f"User: {args.prompt}\nAssistant:"
    prompt_tokens = torch.tensor([tokenizer.encode(prompt_text, bos=True, eos=False)], dtype=torch.long)

    # Generate
    print("\nGenerating response...")
    print(f"Audio 1: {args.audio1}")
    print(f"Audio 2: {args.audio2}")
    print(f"Prompt: {args.prompt}")
    print("-" * 80)

    with torch.no_grad():
        generated = model.generate(
            audio1_path=args.audio1,
            audio2_path=args.audio2,
            prompt_tokens=prompt_tokens,
            max_gen_len=args.max_gen_len,
            temperature=args.temperature,
            top_p=args.top_p,
        )

    # Decode output
    output_text = tokenizer.decode(generated[0].tolist())
    print(output_text)
    print("-" * 80)


if __name__ == "__main__":
    main()

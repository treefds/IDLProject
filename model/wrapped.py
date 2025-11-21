"""
Wrapped model (GPT2/Llama-7B + mapper).
"""

from typing import Type

import numpy as np
import torch
from torch import nn
from transformers import pipeline

from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer
from transformers import WhisperModel, WhisperProcessor, WhisperConfig, WhisperFeatureExtractor, WhisperTokenizer
from model.mapper import TransformerMapper


# TODO: WIP. Checkpoint version untested. Prompt inclusion unimplemented.

class WrappedALLM(nn.Module):
    def __init__(self, prefix_length : int, mapper_class : Type[TransformerMapper], device="cpu", load_pretrained=True):
        super().__init__()
        self.device = device

        # Load Whisper

        tag_whisper_pretrained = "/ocean/projects/cis250230p/shared/checkpoints/openai/whisper-small"
        tag_llm_pretrained = "/ocean/projects/cis250230p/shared/checkpoints/gpt2"
        
        if load_pretrained:
            self.processor = WhisperProcessor.from_pretrained(tag_whisper_pretrained)# .to(device)
            self.whisper = WhisperModel.from_pretrained(tag_whisper_pretrained).to(device)
            self.llm = GPT2LMHeadModel.from_pretrained(tag_llm_pretrained).to(device)
            self.tokenizer = GPT2Tokenizer.from_pretrained(tag_llm_pretrained)
        else:
            whisper_config = WhisperConfig.from_pretrained(tag_whisper_pretrained)
            llm_config = GPT2Config.from_pretrained(tag_llm_pretrained)
            self.processor = WhisperProcessor.from_pretrained(tag_whisper_pretrained)
            self.whisper = WhisperModel(whisper_config) 
            self.tokenizer = GPT2Tokenizer.from_pretrained(tag_llm_pretrained)
            self.llm = GPT2LMHeadModel(llm_config)
            
        # TODO: add configs
        self.mapper = mapper_class(self.whisper.config.d_model, self.llm.config.hidden_size, prefix_length).to(device)

    @torch.no_grad()
    def generate_text_response(self, audio, prompt, temperature=1.0):
        # 1. Encode audio
        inputs = self.processor(audio, return_tensors="pt").to(self.device)
        # (lambda **x: print(x))(**inputs)   # uncomment to check
        decoder_input_ids = torch.tensor([[1, 1]]) * self.whisper.config.decoder_start_token_id
        whisper_outputs = self.whisper(decoder_input_ids=decoder_input_ids, **inputs)
        whisper_embeds = whisper_outputs.last_hidden_state
        pooled = whisper_embeds.mean(dim=1)
        # 2. Map to LLM prefix
        prefix_embeds = self.mapper(pooled)  # [1, prefix_len, llm_emb_dim]

        # 2.5 Generate input_ids for the text prompt
        tokenized = self.tokenizer(prompt, return_tensors="pt")
        input_ids = tokenized["input_ids"].to(self.device)
        token_embeds = self.llm.transformer.wte(input_ids)

        # 3. Generate tokens autoregressively
        full_embeds = torch.cat([prefix_embeds, token_embeds], dim=1)

        response = self.generate_beam(sids_prefix=full_embeds)
        return response


    def generate_beam(self, beam_size: int = 1, sids_prefix=None, entry_length=80, temperature=1., stop_token: str = ' <|endoftext|>'):
        """
        Generate from embeddings (instead of tokens).
        Code excerpted from https://github.com/rmokady/CLIP_prefix_caption/blob/main/predict.py
                            https://github.com/massabaali7/CoLMbo/blob/main/wrapper.py
        """
        stop_token_index = self.tokenizer.encode(stop_token)[0]
        tokens = None
        scores = None
        device = next(self.llm.parameters()).device
        seq_lengths = torch.ones(beam_size, device=device)
        is_stopped = torch.zeros(beam_size, device=device, dtype=torch.bool)
        with torch.no_grad():
            generated = sids_prefix # sid embedding
            for i in range(entry_length):
                outputs = self.llm(inputs_embeds=generated)
                logits = outputs.logits
                logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)
                logits = logits.softmax(-1).log()
                if scores is None:
                    scores, next_tokens = logits.topk(beam_size, -1)
                    generated = generated.expand(beam_size, *generated.shape[1:])
                    next_tokens, scores = next_tokens.permute(1, 0), scores.squeeze(0)
                    if tokens is None:
                        tokens = next_tokens
                    else:
                        tokens = tokens.expand(beam_size, *tokens.shape[1:])
                        tokens = torch.cat((tokens, next_tokens), dim=1)
                else:
                    logits[is_stopped] = -float(np.inf)
                    logits[is_stopped, 0] = 0
                    scores_sum = scores[:, None] + logits
                    seq_lengths[~is_stopped] += 1
                    scores_sum_average = scores_sum / seq_lengths[:, None]
                    scores_sum_average, next_tokens = scores_sum_average.view(-1).topk(beam_size, -1)
                    next_tokens_source = next_tokens // scores_sum.shape[1]
                    seq_lengths = seq_lengths[next_tokens_source]
                    next_tokens = next_tokens % scores_sum.shape[1]
                    next_tokens = next_tokens.unsqueeze(1)
                    tokens = tokens[next_tokens_source]
                    tokens = torch.cat((tokens, next_tokens), dim=1)
                    generated = generated[next_tokens_source]
                    scores = scores_sum_average * seq_lengths
                    is_stopped = is_stopped[next_tokens_source]
                
                next_token_embed = self.llm.transformer.wte(next_tokens.squeeze()).view(generated.shape[0], 1, -1)
                generated = torch.cat((generated, next_token_embed), dim=1)
                is_stopped = is_stopped + next_tokens.eq(stop_token_index).squeeze()
                if is_stopped.all():
                    break
        scores = scores / seq_lengths
        output_list = tokens.cpu().numpy()
        ############ Added for attn plot ###########
        # token_list = []
        # text_list = []
        # for output, length in zip(output_list, seq_lengths):
        #     for item in output[:int(length)]:
        #         token_list.append(item)
        #         text_list.append(self.tokenizer.decode(item))
        ############ Added for attn plot ###########
        output_texts = [self.tokenizer.decode(output[:int(length)]) for output, length in zip(output_list, seq_lengths)]
        order = scores.argsort(descending=True)
        output_texts = [output_texts[i] for i in order]
        return output_texts


if __name__ == "__main__":
    allm = WrappedALLM(40, TransformerMapper, "cpu", True)
    print(allm)
    waveform = torch.randn(16000)   # one second
    print(f"Input: {waveform.shape}")
    ans = allm.generate_text_response(waveform, "Is it real or fake?")
    print(f"Output: {ans}")
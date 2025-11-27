"""
Chain-of-Thought (CoT) Reasoning Module.

This module implements the chain-of-thought reasoning for deepfake detection,
including thinking token injection and rationale generation.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass

from model.evidence_serializer import SerializedEvidence
from model.logger import get_logger


@dataclass
class CoTOutput:
    """Output from CoT reasoning."""
    rationale: str  # Generated reasoning rationale
    verdict: str  # Final verdict: "authentic" or "deepfake"
    rationale_tokens: Optional[torch.Tensor] = None  # Token IDs for rationale
    verdict_tokens: Optional[torch.Tensor] = None  # Token IDs for verdict
    logits: Optional[torch.Tensor] = None  # Model logits


class CoTPromptBuilder:
    """
    Builds prompts for chain-of-thought reasoning.
    
    Thinking tokens are injected to guide the model's reasoning before classification.
    """
    
    def __init__(self,
                 thinking_token: str = "<think>",
                 end_thinking_token: str = "</think>"):
        """
        Initialize the prompt builder.
        
        Args:
            thinking_token: Start token for reasoning block
            end_thinking_token: End token for reasoning block
        """
        self.thinking_token = thinking_token
        self.end_thinking_token = end_thinking_token
    
    def build_prompt(self,
                     evidence: SerializedEvidence,
                     include_thinking: bool = True) -> str:
        """
        Build prompt with evidence and thinking tokens.
        
        Args:
            evidence: Serialized evidence from feature extraction
            include_thinking: Whether to include thinking token markers
            
        Returns:
            Complete prompt string
        """
        prompt_parts = []
        
        # Add evidence
        prompt_parts.append(evidence.text_prompt)
        prompt_parts.append("")
        
        # Add thinking token markers
        if include_thinking:
            prompt_parts.append(self.thinking_token)
            prompt_parts.append("")
        
        return "\n".join(prompt_parts)
    
    def build_inference_prompt(self, evidence: SerializedEvidence) -> str:
        """
        Build prompt for inference (with thinking tokens).
        
        Args:
            evidence: Serialized evidence
            
        Returns:
            Inference prompt
        """
        return self.build_prompt(evidence, include_thinking=True)
    
    def build_training_prompt(self,
                             evidence: SerializedEvidence,
                             ground_truth_rationale: Optional[str] = None,
                             ground_truth_label: Optional[str] = None) -> str:
        """
        Build prompt for training (with ground truth reasoning).
        
        Args:
            evidence: Serialized evidence
            ground_truth_rationale: Optional ground truth reasoning
            ground_truth_label: Optional ground truth label
            
        Returns:
            Training prompt
        """
        prompt_parts = []
        
        # Add evidence
        prompt_parts.append(evidence.text_prompt)
        prompt_parts.append("")
        
        # Add thinking tokens
        prompt_parts.append(self.thinking_token)
        
        # Add ground truth rationale if available
        if ground_truth_rationale:
            prompt_parts.append(ground_truth_rationale)
        else:
            # Placeholder for rationale generation
            prompt_parts.append("F0 mean diff: ...; jitter/shimmer: ...; "
                              "f1/f2 smoothness: ...; energy var: ...; "
                              "pause histogram: ...; breath rate: ...")
        
        prompt_parts.append(self.end_thinking_token)
        prompt_parts.append("")
        
        # Add ground truth verdict
        if ground_truth_label:
            prompt_parts.append(f"The given audio is {ground_truth_label}.")
        
        return "\n".join(prompt_parts)


class CoTReasoner:
    """
    Chain-of-thought reasoner for deepfake detection.
    
    This class handles the generation of reasoning rationales and final verdicts
    based on acoustic evidence.
    """
    
    def __init__(self,
                 tokenizer,
                 llm_model,
                 thinking_token: str = "<think>",
                 end_thinking_token: str = "</think>",
                 max_rationale_length: int = 200,
                 temperature: float = 0.7):
        """
        Initialize the CoT reasoner.
        
        Args:
            tokenizer: Tokenizer for the LLM
            llm_model: LLM model for generation
            thinking_token: Start token for reasoning block
            end_thinking_token: End token for reasoning block
            max_rationale_length: Maximum length for rationale generation
            temperature: Temperature for generation
        """
        self.tokenizer = tokenizer
        self.llm_model = llm_model
        self.prompt_builder = CoTPromptBuilder(thinking_token, end_thinking_token)
        self.max_rationale_length = max_rationale_length
        self.temperature = temperature
        
        # Register special tokens if needed
        self._register_special_tokens()
    
    def _register_special_tokens(self):
        """Register special thinking tokens with tokenizer if needed."""
        if hasattr(self.tokenizer, 'add_tokens'):
            special_tokens = [
                self.prompt_builder.thinking_token,
                self.prompt_builder.end_thinking_token
            ]
            # Only add if not already present
            for token in special_tokens:
                if token not in self.tokenizer.get_vocab():
                    self.tokenizer.add_tokens([token])
    
    def generate_rationale_and_verdict(self,
                                       evidence: SerializedEvidence,
                                       audio_embeddings: Optional[torch.Tensor] = None) -> CoTOutput:
        """
        Generate rationale and verdict from evidence.
        
        Args:
            evidence: Serialized evidence
            audio_embeddings: Optional pre-computed audio embeddings
            
        Returns:
            CoTOutput with rationale and verdict
        """
        # Build prompt
        prompt = self.prompt_builder.build_inference_prompt(evidence)
        
        # Log prompt
        logger = get_logger()
        if logger:
            logger.log_prompt(
                prompt=prompt,
                prompt_type="inference",
                metadata={
                    "max_rationale_length": self.max_rationale_length,
                    "temperature": self.temperature
                }
            )
        
        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        input_ids = input_ids.to(self.llm_model.device if hasattr(self.llm_model, 'device') else next(self.llm_model.parameters()).device)
        
        # Generate
        with torch.no_grad():
            outputs = self.llm_model.generate(
                input_ids,
                max_length=input_ids.shape[1] + self.max_rationale_length,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.encode(self.prompt_builder.end_thinking_token)[0] if self.prompt_builder.end_thinking_token in self.tokenizer.get_vocab() else self.tokenizer.eos_token_id,
            )
        
        # Decode generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # Parse rationale and verdict
        rationale, verdict = self._parse_output(generated_text, prompt)
        
        # Log reasoning output
        if logger:
            logger.log_reasoning(
                rationale=rationale,
                verdict=verdict,
                metadata={
                    "generated_length": len(generated_text),
                    "rationale_length": len(rationale) if rationale else 0
                }
            )
        
        return CoTOutput(
            rationale=rationale,
            verdict=verdict,
            rationale_tokens=outputs[0],
            logits=None,
        )
    
    def _parse_output(self, generated_text: str, prompt: str) -> Tuple[str, str]:
        """
        Parse generated text to extract rationale and verdict.
        
        Args:
            generated_text: Complete generated text
            verdict_text: Verdict sentence
            
        Returns:
            Tuple of (rationale, verdict)
        """
        thinking_start = self.prompt_builder.thinking_token
        thinking_end = self.prompt_builder.end_thinking_token
        
        # Extract rationale (between thinking tokens)
        rationale = ""
        verdict = ""
        
        if thinking_start in generated_text and thinking_end in generated_text:
            start_idx = generated_text.find(thinking_start) + len(thinking_start)
            end_idx = generated_text.find(thinking_end)
            if end_idx > start_idx:
                rationale = generated_text[start_idx:end_idx].strip()
        
        rationale = generated_text   # overwrite

        # Extract verdict (look for "authentic" or "deepfake")
        verdict_markers = [
            ("authentic", "authentic"),
            ("deepfake", "deepfake"),
            ("fake", "deepfake"),
            ("real", "authentic"),
            ("genuine", "authentic"),
        ]
        
        generated_lower = generated_text.lower()
        for marker, label in verdict_markers:
            if marker in generated_lower:
                verdict = label
                break
        
        # If no explicit verdict found, try to infer from rationale
        if not verdict:
            if "fake" in rationale.lower() or "synthetic" in rationale.lower():
                verdict = "deepfake"
            elif "real" in rationale.lower() or "genuine" in rationale.lower() or "authentic" in rationale.lower():
                verdict = "authentic"
            else:
                verdict = "unknown"
        
        return rationale, verdict
    
    def forward(self,
                evidence: SerializedEvidence,
                audio_embeddings: Optional[torch.Tensor] = None,
                target_rationale: Optional[str] = None,
                target_label: Optional[str] = None) -> Dict[str, Any]:
        """
        Forward pass for training or inference.
        
        Args:
            evidence: Serialized evidence
            audio_embeddings: Optional pre-computed audio embeddings
            target_rationale: Optional target rationale (for training)
            target_label: Optional target label (for training)
            
        Returns:
            Dictionary with outputs and intermediate states
        """
        if target_rationale is not None or target_label is not None:
            # Training mode
            prompt = self.prompt_builder.build_training_prompt(
                evidence, target_rationale, target_label
            )
        else:
            # Inference mode
            prompt = self.prompt_builder.build_inference_prompt(evidence)
        
        # Log prompt for training
        logger = get_logger()
        if logger and target_rationale is not None:
            logger.log_prompt(
                prompt=prompt,
                prompt_type="training",
                metadata={
                    "has_target_rationale": target_rationale is not None,
                    "has_target_label": target_label is not None
                }
            )
        
        # Tokenize
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        input_ids = input_ids.to(self.llm_model.device if hasattr(self.llm_model, 'device') else next(self.llm_model.parameters()).device)
        
        # Forward through model
        outputs = self.llm_model(input_ids)
        logits = outputs.logits
        
        # For training, compute loss positions
        # For inference, generate text
        if target_rationale is None and target_label is None:
            # Inference: generate
            cot_output = self.generate_rationale_and_verdict(evidence, audio_embeddings)
            return {
                "output": cot_output,
                "logits": logits,
                "input_ids": input_ids,
            }
        else:
            # Training: return logits and input_ids
            return {
                "logits": logits,
                "input_ids": input_ids,
            }


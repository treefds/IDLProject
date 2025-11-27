"""
CoT-augmented Speech-Language Model for Deepfake Detection.

This module implements the complete architecture:
- Pretrained audio encoder (WavLM/HuBERT)
- Feature extraction
- Evidence serialization
- Chain-of-thought reasoning
- Classification with interpretable rationales
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple, List
from dataclasses import dataclass

from model.audio_encoder import AudioEncoder, AudioEncoderType
from model.mapper import TransformerMapper
from model.feature_extractor import ComprehensiveFeatureExtractor, AcousticFeatures
from model.evidence_serializer import EvidenceSerializer, SerializedEvidence
from model.cot_reasoning import CoTReasoner, CoTPromptBuilder
from model.logger import get_logger


@dataclass
class CoTModelOutput:
    """Output from CoT model."""
    logits: torch.Tensor  # Classification logits
    rationale_logits: Optional[torch.Tensor] = None  # Rationale token logits
    reconstructed_features: Optional[torch.Tensor] = None  # Reconstructed features
    rationale: Optional[str] = None  # Generated rationale text
    verdict: Optional[str] = None  # Generated verdict


class RationaleProjector(nn.Module):
    """
    Projector for reconstructing acoustic features from rationale tokens.
    
    We need a rationale projector f_rationale
    that maps rationale tokens back to acoustic feature space for the
    weighted feature reconstruction loss.
    """
    
    def __init__(self,
                 llm_hidden_size: int,
                 feature_dim: int,
                 num_layers: int = 2):
        """
        Initialize the rationale projector.
        
        Args:
            llm_hidden_size: Hidden size of the LLM
            feature_dim: Dimension of acoustic features
            num_layers: Number of MLP layers
        """
        super().__init__()
        
        layers = []
        in_dim = llm_hidden_size
        
        for i in range(num_layers - 1):
            out_dim = llm_hidden_size // 2 if i == 0 else llm_hidden_size // 4
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            in_dim = out_dim
        
        layers.append(nn.Linear(in_dim, feature_dim))
        self.projection = nn.Sequential(*layers)
    
    def forward(self, rationale_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Project rationale embeddings to feature space.
        
        Args:
            rationale_embeddings: Embeddings of shape [B, T, D] or [B, D]
            
        Returns:
            Reconstructed features of shape [B, T, feature_dim] or [B, feature_dim]
        """
        if rationale_embeddings.dim() == 2:
            # [B, D] -> [B, feature_dim]
            return self.projection(rationale_embeddings)
        else:
            # [B, T, D] -> [B, T, feature_dim]
            B, T, D = rationale_embeddings.shape
            rationale_embeddings = rationale_embeddings.view(B * T, D)
            features = self.projection(rationale_embeddings)
            features = features.view(B, T, -1)
            return features


class CoTDeepfakeModel(nn.Module):
    """
    CoT-augmented Speech-Language Model for Deepfake Detection.
    
    This model implements the architecture:
    - Audio encoder (WavLM/HuBERT/Whisper)
    - Projector to align audio and LLM embeddings
    - Feature extraction for evidence
    - Evidence serialization
    - Chain-of-thought reasoning
    - Classification with interpretable rationales
    
    The training objective combines:
    - Classification accuracy
    - Next-token prediction of reasoning process
    - Weighted feature reconstruction
    """
    
    def __init__(self,
                 # Audio encoder
                 audio_encoder_type: str = "wavlm",
                 audio_encoder_name: Optional[str] = None,
                 freeze_audio_encoder: bool = True,
                 
                 # LLM
                 llm_model=None,  # Pretrained LLM model
                 llm_tokenizer=None,  # Tokenizer
                 freeze_llm: bool = True,
                 
                 # Projector
                 prefix_length: int = 40,
                 mapper_class=TransformerMapper,
                 
                 # Feature extraction
                 enable_phonemes: bool = False,
                 enable_breath_detection: bool = True,
                 
                 # CoT
                 thinking_token: str = "<think>",
                 end_thinking_token: str = "</think>",
                 
                 # Rationale projector
                 feature_dim: int = 50,  # Dimension of acoustic features
                 
                 # Classification
                 num_classes: int = 2,  # binary: authentic vs deepfake
                 
                 # Device
                 device: str = "auto"):
        """
        Initialize the CoT Deepfake Detection Model.
        
        Args:
            audio_encoder_type: Type of audio encoder (wavlm, hubert, whisper)
            audio_encoder_name: Specific model name/checkpoint
            freeze_audio_encoder: Whether to freeze audio encoder
            llm_model: Pretrained LLM model
            llm_tokenizer: Tokenizer for LLM
            freeze_llm: Whether to freeze LLM
            prefix_length: Length of prefix embeddings
            mapper_class: Class for projector mapper
            enable_phonemes: Whether to extract phoneme features
            enable_breath_detection: Whether to detect breath events
            thinking_token: Start token for reasoning block
            end_thinking_token: End token for reasoning block
            feature_dim: Dimension of acoustic features
            num_classes: Number of classes (2 for binary classification)
            device: Device to use for computation
        """
        super().__init__()
        
        # Device
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Audio encoder
        self.audio_encoder = AudioEncoder(
            encoder_type=audio_encoder_type,
            model_name=audio_encoder_name,
            freeze=freeze_audio_encoder,
            device=self.device
        )
        
        # LLM
        self.llm = llm_model
        self.tokenizer = llm_tokenizer
        
        # Move LLM to device
        if self.llm is not None:
            self.llm = self.llm.to(self.device)
        
        # Resize token embeddings if new special tokens were added
        if self.llm is not None and self.tokenizer is not None:
            self._resize_token_embeddings()
        
        if freeze_llm and self.llm is not None:
            for param in self.llm.parameters():
                param.requires_grad = False
        
        # Projector (maps audio embeddings to LLM space)
        audio_hidden_size = self._get_audio_hidden_size()
        llm_hidden_size = self._get_llm_hidden_size()
        
        self.mapper = mapper_class(
            audio_dim=audio_hidden_size,
            llm_dim=llm_hidden_size,
            prefix_length=prefix_length
        ).to(self.device)
        
        # Feature extractor
        self.feature_extractor = ComprehensiveFeatureExtractor(
            sample_rate=16000,
            device=self.device,
            enable_phonemes=enable_phonemes,
            enable_breath_detection=enable_breath_detection
        )
        
        # Evidence serializer
        self.evidence_serializer = EvidenceSerializer(normalize=True)
        
        # Store thinking tokens
        self.thinking_token = thinking_token
        self.end_thinking_token = end_thinking_token
        
        # CoT reasoner
        if self.llm is not None and self.tokenizer is not None:
            self.cot_reasoner = CoTReasoner(
                tokenizer=self.tokenizer,
                llm_model=self.llm,
                thinking_token=thinking_token,
                end_thinking_token=end_thinking_token
            )
        else:
            self.cot_reasoner = None
        
        # Rationale projector (for feature reconstruction)
        self.rationale_projector = RationaleProjector(
            llm_hidden_size=llm_hidden_size,
            feature_dim=feature_dim,
            num_layers=2
        ).to(self.device)
        
        # Classification head
        self.classifier = nn.Linear(llm_hidden_size, num_classes).to(self.device)
        
        # Loss weights
        self.lambda_cls = 0.0  # Classification loss weight
        self.lambda_tok = 1.0  # Next-token prediction loss weight
        self.lambda_feat = 0.0  # Feature reconstruction loss weight
    
    def _get_audio_hidden_size(self) -> int:
        """Get hidden size of audio encoder."""
        if hasattr(self.audio_encoder.encoder, 'config'):
            return self.audio_encoder.encoder.config.hidden_size
        else:
            # Default sizes
            if self.audio_encoder.encoder_type == AudioEncoderType.WAVLM:
                return 768
            elif self.audio_encoder.encoder_type == AudioEncoderType.HUBERT:
                return 768
            elif self.audio_encoder.encoder_type == AudioEncoderType.WHISPER:
                return 768
            else:
                return 768
    
    def _get_llm_hidden_size(self) -> int:
        """Get hidden size of LLM."""
        if self.llm is None:
            return 768  # Default
        if hasattr(self.llm, 'config'):
            return self.llm.config.hidden_size
        elif hasattr(self.llm, 'transformer') and hasattr(self.llm.transformer, 'wte'):
            return self.llm.transformer.wte.embedding_dim
        else:
            return 768  # Default
    
    def _resize_token_embeddings(self):
        """Resize token embeddings if new special tokens were added."""
        if self.tokenizer is None or self.llm is None:
            return
        
        # Use the thinking tokens from the model config
        thinking_token = getattr(self, 'thinking_token', '<think>')
        end_thinking_token = getattr(self, 'end_thinking_token', '</think>')
        special_tokens = [thinking_token, end_thinking_token]
        
        # Check if special tokens need to be added
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, 'get_vocab') else {}
        num_added = 0
        
        for token in special_tokens:
            if token not in vocab:
                num_added += 1
        
        if num_added > 0:
            # Add special tokens to tokenizer
            try:
                self.tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
            except Exception:
                # If add_special_tokens fails, try add_tokens
                self.tokenizer.add_tokens(special_tokens)
            
            # Resize model embeddings to match new vocab size
            if hasattr(self.llm, 'resize_token_embeddings'):
                self.llm.resize_token_embeddings(len(self.tokenizer))
            elif hasattr(self.llm, 'transformer') and hasattr(self.llm.transformer, 'wte'):
                # For GPT2-like models
                old_emb = self.llm.transformer.wte
                new_vocab_size = len(self.tokenizer)
                
                if new_vocab_size > old_emb.num_embeddings:
                    new_emb = nn.Embedding(
                        new_vocab_size,
                        old_emb.embedding_dim,
                        padding_idx=old_emb.padding_idx if hasattr(old_emb, 'padding_idx') else None
                    )
                    new_emb.weight.data[:old_emb.num_embeddings] = old_emb.weight.data
                    # Initialize new tokens with small random values
                    nn.init.normal_(
                        new_emb.weight.data[old_emb.num_embeddings:],
                        mean=0.0,
                        std=0.02
                    )
                    self.llm.transformer.wte = new_emb
                    
                    # Also update lm_head if it exists
                    if hasattr(self.llm, 'lm_head'):
                        old_lm_head = self.llm.lm_head
                        new_lm_head = nn.Linear(
                            old_lm_head.in_features,
                            new_vocab_size,
                            bias=old_lm_head.bias is not None
                        )
                        new_lm_head.weight.data[:old_lm_head.out_features] = old_lm_head.weight.data
                        if old_lm_head.bias is not None:
                            new_lm_head.bias.data[:old_lm_head.out_features] = old_lm_head.bias.data
                        self.llm.lm_head = new_lm_head
    
    def forward(self,
                audio_s1: torch.Tensor,
                audio_s2: torch.Tensor,
                sample_rate: int = 16000,
                labels: Optional[torch.Tensor] = None,
                target_rationales: Optional[List[str]] = None,
                target_features: Optional[torch.Tensor] = None) -> CoTModelOutput:
        """
        Forward pass for paired audio inputs.
        
        The task is: given a pair (x^(1), x^(2))
        from Speaker 1 and Speaker 2, determine if Speaker 2 is deepfaking Speaker 1.
        
        Args:
            audio_s1: Audio from speaker 1 [B, T1]
            audio_s2: Audio from speaker 2 [B, T2]
            sample_rate: Sample rate of audio
            labels: Ground truth labels [B] (0=authentic, 1=deepfake)
            target_rationales: Optional target rationales for training
            target_features: Optional target feature vectors for reconstruction loss
            
        Returns:
            CoTModelOutput with logits, rationale, and verdict
        """
        # 1. Encode audio
        embeddings_s1 = self.audio_encoder.encode(audio_s1, sample_rate)
        embeddings_s2 = self.audio_encoder.encode(audio_s2, sample_rate)
        
        # Pool embeddings
        pooled_s1 = self.audio_encoder.pool(embeddings_s1, method="mean")
        pooled_s2 = self.audio_encoder.pool(embeddings_s2, method="mean")
        
        # 2. Extract acoustic features
        features_s1 = self.feature_extractor.extract_all_features(audio_s1, sample_rate)
        features_s2 = self.feature_extractor.extract_all_features(audio_s2, sample_rate)
        
        # Log feature extraction
        logger = get_logger()
        if logger:
            logger.log_feature_extraction(
                features=features_s2,
                audio_info={
                    "audio_s1_length": audio_s1.shape[-1] if audio_s1.dim() > 0 else 0,
                    "audio_s2_length": audio_s2.shape[-1] if audio_s2.dim() > 0 else 0,
                    "sample_rate": sample_rate
                }
            )
        
        # 3. Serialize evidence (for batch, use first item for text prompt)
        evidence = self.evidence_serializer.serialize(features_s1, features_s2, batch_idx=0)
        
        # 4. Map audio embeddings to LLM space
        prefix_s1 = self.mapper(pooled_s1)  # [B, prefix_length, llm_dim]
        prefix_s2 = self.mapper(pooled_s2)  # [B, prefix_length, llm_dim]
        
        # Combine prefixes (concatenate or mean)
        prefix_combined = torch.cat([prefix_s1, prefix_s2], dim=1)  # [B, 2*prefix_length, llm_dim]
        
        # Get batch size
        batch_size = prefix_combined.shape[0]
        
        # Log model forward
        if logger:
            logger.log_model_forward(
                batch_size=batch_size,
                audio_lengths={
                    "s1_length": audio_s1.shape[-1] if audio_s1.dim() > 0 else 0,
                    "s2_length": audio_s2.shape[-1] if audio_s2.dim() > 0 else 0
                },
                mode="training" if self.training else "inference"
            )
        
        # 5. Build prompt and tokenize
        prompt_builder = CoTPromptBuilder(
            thinking_token=self.cot_reasoner.prompt_builder.thinking_token if self.cot_reasoner else "<think>",
            end_thinking_token=self.cot_reasoner.prompt_builder.end_thinking_token if self.cot_reasoner else "</think>"
        )
        
        if self.training and target_rationales is not None:
            prompt = prompt_builder.build_training_prompt(
                evidence, target_rationales[0] if target_rationales else None,
                "deepfake" if labels is not None and labels[0] == 1 else "authentic" if labels is not None else None
            )
            # Log training prompt
            if logger:
                logger.log_prompt(
                    prompt=prompt,
                    prompt_type="training",
                    metadata={
                        "batch_size": batch_size,
                        "has_target_rationale": target_rationales is not None,
                        "has_label": labels is not None
                    }
                )
        else:
            prompt = prompt_builder.build_inference_prompt(evidence)
            # Log inference prompt (if not already logged by CoTReasoner)
            if logger and not self.training:
                logger.log_prompt(
                    prompt=prompt,
                    prompt_type="inference",
                    metadata={"batch_size": batch_size}
                )
        
        # Tokenize prompt - use tokenizer() for proper tokenization
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        tokenized = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512  # Limit prompt length
        )
        prompt_ids = tokenized["input_ids"].to(self.device)  # [1, seq_len]
        
        # Ensure token IDs are within valid range
        vocab_size = len(self.tokenizer)
        prompt_ids = torch.clamp(prompt_ids, 0, vocab_size - 1)
        
        # Ensure LLM embedding layer is on the correct device
        if hasattr(self.llm, 'transformer') and hasattr(self.llm.transformer, 'wte'):
            if next(self.llm.transformer.wte.parameters()).device != self.device:
                self.llm.to(self.device)
        
        prompt_embeds = self.llm.transformer.wte(prompt_ids)  # [1, seq_len, llm_dim]
        
        # Expand prompt_embeds to match batch size
        if batch_size > 1:
            # Repeat the prompt embeddings for all items in the batch
            prompt_embeds = prompt_embeds.repeat(batch_size, 1, 1)  # [B, seq_len, llm_dim]
        
        # Combine prefix and prompt
        full_embeds = torch.cat([prefix_combined, prompt_embeds], dim=1)  # [B, 2*prefix_length + seq_len, llm_dim]
        
        # 6. Forward through LLM
        # For GPT2, we need to use output_hidden_states=True to get hidden states
        llm_outputs = self.llm(
            inputs_embeds=full_embeds,
            output_hidden_states=True
        )
        
        # Handle different output formats from different LLMs
        if hasattr(llm_outputs, 'last_hidden_state'):
            llm_hidden_states = llm_outputs.last_hidden_state  # [B, seq_len, llm_dim]
        elif hasattr(llm_outputs, 'hidden_states') and llm_outputs.hidden_states is not None:
            # GPT2 returns hidden_states as a tuple/list of all layer outputs
            # Take the last layer (the final hidden states)
            if isinstance(llm_outputs.hidden_states, (tuple, list)):
                llm_hidden_states = llm_outputs.hidden_states[-1]  # [B, seq_len, llm_dim]
            else:
                llm_hidden_states = llm_outputs.hidden_states
        else:
            # Fallback: use the input embeddings (not ideal, but works)
            llm_hidden_states = full_embeds
        
        logits = llm_outputs.logits  # [B, seq_len, vocab_size]
        
        # 7. Classification (use last hidden state)
        cls_hidden = llm_hidden_states[:, -1, :]  # [B, llm_dim]
        cls_logits = self.classifier(cls_hidden)  # [B, num_classes]
        
        # 8. Rationale generation (for inference) or extraction (for training)
        rationale_logits = None
        reconstructed_features = None
        rationale = None
        verdict = None
        
        if not self.training and self.cot_reasoner is not None:
            # Inference: generate rationale and verdict
            cot_output = self.cot_reasoner.generate_rationale_and_verdict(evidence) # TODO
            rationale = cot_output.rationale
            verdict = cot_output.verdict
            
            # Log prediction
            if logger:
                logger.log_prediction(
                    prediction=verdict,
                    confidence=None  # Could extract from logits if needed
                )
        
        # 9. Feature reconstruction (for training)
        if self.training:
            # Use last hidden state for feature reconstruction
            rationale_embeds = cls_hidden

            # Rationale token logits (for next-token prediction loss)
            # Find thinking token positions in prompt
            rationale_logits = logits[:, prefix_combined.shape[1]:, :]  # Rationale token logits

            if target_features is not None:
                reconstructed_features = self.rationale_projector(rationale_embeds)  # [B, feature_dim]
        
        return CoTModelOutput(
            logits=cls_logits,
            rationale_logits=rationale_logits,
            reconstructed_features=reconstructed_features,
            rationale=rationale,
            verdict=verdict
        )
    
    def compute_loss(self,
                     output: CoTModelOutput,
                     labels: torch.Tensor,
                     target_rationales: Optional[List[str]] = None,
                     target_features: Optional[torch.Tensor] = None,
                     feature_weights: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute training loss.
        
        The loss combines:
        - Classification loss: L_cls = λ_cls * CE(y, ŷ)
        - Next-token prediction: L_tok = λ_tok * Σ_t CE(r_t, r̂_t)
        - Feature reconstruction: L_feat = λ_feat * ||w ⊙ (φ̂ - φ)||²
        
        Args:
            output: Model output
            labels: Ground truth labels [B]
            target_rationales: Optional target rationales
            target_features: Optional target feature vectors
            feature_weights: Optional feature weights for weighted reconstruction
            
        Returns:
            Dictionary with individual and total losses
        """
        losses = {}
        
        # Ensure labels and target_features are on the correct device
        if labels is not None:
            labels = labels.to(self.device)
        if target_features is not None:
            target_features = target_features.to(self.device)
        if feature_weights is not None:
            feature_weights = feature_weights.to(self.device)
        
        # 1. Classification loss
        if labels is not None:
            cls_loss = F.cross_entropy(output.logits, labels)
            losses['cls_loss'] = cls_loss * self.lambda_cls
        else:
            losses['cls_loss'] = torch.tensor(0.0, device=self.device)
        
        # 2. Next-token prediction loss (for rationale generation)
        if output.rationale_logits is not None and target_rationales is not None:
            # Tokenize target rationales
            target_ids = []
            for rationale in target_rationales:
                ids = self.tokenizer.encode(rationale, return_tensors="pt")
                ids = ids.squeeze(0).to(self.device)
                target_ids.append(ids)
            
            # Get the sequence length from rationale_logits
            rationale_seq_len = output.rationale_logits.shape[1]
            batch_size = output.rationale_logits.shape[0]
            
            # Pad or truncate target_ids to match rationale_logits sequence length
            padded_target_ids = []
            for ids in target_ids:
                if len(ids) < rationale_seq_len:
                    # Pad with padding token or EOS token
                    pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                    padding = torch.full((rationale_seq_len - len(ids),), pad_token_id, dtype=torch.long, device=self.device)
                    padded = torch.cat([ids, padding])
                else:
                    # Truncate to match sequence length
                    padded = ids[:rationale_seq_len]
                padded_target_ids.append(padded)
            
            # Ensure batch size matches
            if len(padded_target_ids) < batch_size:
                # Repeat the last item if needed
                last_item = padded_target_ids[-1] if padded_target_ids else torch.zeros(rationale_seq_len, dtype=torch.long, device=self.device)
                padded_target_ids.extend([last_item] * (batch_size - len(padded_target_ids)))
            elif len(padded_target_ids) > batch_size:
                # Truncate to batch size
                padded_target_ids = padded_target_ids[:batch_size]
            
            target_ids_tensor = torch.stack(padded_target_ids)  # [B, rationale_seq_len]

            # Compute loss - ensure shapes match
            if output.rationale_logits.shape[1] > 0 and target_ids_tensor.shape[1] > 0:
                # Reshape instead of view to handle non-contiguous tensors
                rationale_logits_flat = output.rationale_logits.reshape(-1, output.rationale_logits.shape[-1])
                target_ids_flat = target_ids_tensor.reshape(-1)
                
                # Ensure they have the same batch size (sequence length)
                min_len = min(rationale_logits_flat.shape[0], target_ids_flat.shape[0])
                if min_len > 0:
                    tok_loss = F.cross_entropy(
                        rationale_logits_flat[:min_len],
                        target_ids_flat[:min_len]
                    )
                    losses['tok_loss'] = tok_loss * self.lambda_tok
                else:
                    losses['tok_loss'] = torch.tensor(0.0, device=self.device)
            else:
                losses['tok_loss'] = torch.tensor(0.0, device=self.device)
        else:
            losses['tok_loss'] = torch.tensor(0.0, device=self.device)
        
        # 3. Feature reconstruction loss
        if output.reconstructed_features is not None and target_features is not None:
            if feature_weights is None:
                # Equal weights
                feature_weights = torch.ones_like(output.reconstructed_features)
            
            # Weighted reconstruction loss
            feat_diff = output.reconstructed_features - target_features
            feat_loss = torch.mean((feature_weights * feat_diff) ** 2)
            losses['feat_loss'] = feat_loss * self.lambda_feat
        else:
            losses['feat_loss'] = torch.tensor(0.0, device=self.device)
        
        # Total loss
        losses['total_loss'] = (
            losses['cls_loss'] + losses['tok_loss'] + losses['feat_loss']
        )
        
        return losses


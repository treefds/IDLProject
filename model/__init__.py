"""
CoT Deepfake Detection Model Package.

This package implements the chain-of-thought reasoning architecture for
speech deepfake detection.
"""

from model.cot_model import CoTDeepfakeModel, CoTModelOutput
from model.feature_extractor import ComprehensiveFeatureExtractor, AcousticFeatures
from model.evidence_serializer import EvidenceSerializer, SerializedEvidence
from model.cot_reasoning import CoTReasoner, CoTPromptBuilder, CoTOutput
from model.audio_encoder import AudioEncoder, AudioEncoderType, create_audio_encoder
from model.mapper import TransformerMapper
from model.logger import ModelLogger, get_logger, set_logger, create_logger

__all__ = [
    'CoTDeepfakeModel',
    'CoTModelOutput',
    'ComprehensiveFeatureExtractor',
    'AcousticFeatures',
    'EvidenceSerializer',
    'SerializedEvidence',
    'CoTReasoner',
    'CoTPromptBuilder',
    'CoTOutput',
    'AudioEncoder',
    'AudioEncoderType',
    'create_audio_encoder',
    'TransformerMapper',
    'ModelLogger',
    'get_logger',
    'set_logger',
    'create_logger',
]


"""
V-JEPA: Video Joint-Embedding Predictive Architecture

A PyTorch implementation of self-supervised video learning
"""

from .model import VJEPA, VJEPAConfig, compute_loss
from .masking import (
    get_masking_strategy,
    RandomMasking,
    TubeMasking,
    BlockMasking,
    FrameMasking,
    AdaptiveMasking
)
from .dataset import VideoDataset, DummyVideoDataset

__version__ = "0.1.0"

__all__ = [
    "VJEPA",
    "VJEPAConfig",
    "compute_loss",
    "get_masking_strategy",
    "RandomMasking",
    "TubeMasking",
    "BlockMasking",
    "FrameMasking",
    "AdaptiveMasking",
    "VideoDataset",
    "DummyVideoDataset",
]

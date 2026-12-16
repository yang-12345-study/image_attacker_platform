"""Score-only Square Attack and decision-only HopSkipJump for CIFAR classifiers."""

from . import A07, A08
from .common import LabelAdapter, ScoreAdapter

__all__ = ['A07', 'A08', 'LabelAdapter', 'ScoreAdapter']

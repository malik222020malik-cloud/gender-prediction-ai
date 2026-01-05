"""
Models module initialization
"""

from .lstm_model import GenderLSTM, GenderLSTMWithFeatures, Attention
from .transformer_model import (
    GenderTransformer,
    GenderTransformerSmall,
    GenderTransformerLarge
)

__all__ = [
    'GenderLSTM',
    'GenderLSTMWithFeatures',
    'Attention',
    'GenderTransformer',
    'GenderTransformerSmall',
    'GenderTransformerLarge'
]

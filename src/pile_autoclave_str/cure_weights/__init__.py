"""Autoclave curing strength gradient accumulation, clipping, and step-size scheduling."""

from .contracts import (
    DecayScheduleConfig,
    ModelEvaluationMetrics,
    StrengthGradientStep,
    WeightUpdateProposal,
)
from .service import CureWeightOptimizer

__all__ = [
    "CureWeightOptimizer",
    "DecayScheduleConfig",
    "ModelEvaluationMetrics",
    "StrengthGradientStep",
    "WeightUpdateProposal",
]

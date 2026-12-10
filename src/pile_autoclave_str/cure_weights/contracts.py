"""Contracts for compressive strength regression weight optimization and schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DecayScheduleConfig:
    """Deterministic step-size decay and gradient clipping configuration."""

    schedule_kind: str = "inverse_sqrt"
    decay_rate: float = 0.15
    min_lr: float = 0.005
    cosine_horizon: int = 120
    l2_lambda: float = 0.01
    max_grad_norm: float = 12.0
    max_bias_step_mpa: float = 4.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_kind": self.schedule_kind,
            "decay_rate": self.decay_rate,
            "min_lr": self.min_lr,
            "cosine_horizon": self.cosine_horizon,
            "l2_lambda": self.l2_lambda,
            "max_grad_norm": self.max_grad_norm,
            "max_bias_step_mpa": self.max_bias_step_mpa,
        }


@dataclass(frozen=True)
class StrengthGradientStep:
    """Regularized and clipped gradient derived from a merged kettle reduction."""

    raw_grad_w: tuple[float, ...]
    raw_grad_b: float
    clipped_grad_w: tuple[float, ...]
    clipped_grad_b: float
    pre_clip_norm: float
    post_clip_norm: float
    was_clipped: bool
    effective_lr: float
    step_index: int


@dataclass(frozen=True)
class WeightUpdateProposal:
    """Candidate autoclave curing model weights produced after full-kettle aggregation."""

    source_version: int
    source_revision_token: str
    next_step_index: int
    new_weights: tuple[float, ...]
    new_bias_mpa: float
    weight_delta_l2: float
    bias_delta_mpa: float
    gradient_step: StrengthGradientStep
    valid_pile_count: int
    empty_rack_count: int
    quarantined_count: int
    rmse_mpa: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_version": self.source_version,
            "source_revision_token": self.source_revision_token,
            "next_step_index": self.next_step_index,
            "new_weights": list(self.new_weights),
            "new_bias_mpa": self.new_bias_mpa,
            "weight_delta_l2": self.weight_delta_l2,
            "bias_delta_mpa": self.bias_delta_mpa,
            "effective_lr": self.gradient_step.effective_lr,
            "pre_clip_norm": self.gradient_step.pre_clip_norm,
            "post_clip_norm": self.gradient_step.post_clip_norm,
            "was_clipped": self.gradient_step.was_clipped,
            "valid_pile_count": self.valid_pile_count,
            "empty_rack_count": self.empty_rack_count,
            "quarantined_count": self.quarantined_count,
            "rmse_mpa": self.rmse_mpa,
        }


@dataclass(frozen=True)
class ModelEvaluationMetrics:
    """Deterministic post-update compressive strength fit evaluation metrics."""

    valid_count: int
    mae_mpa: float
    rmse_mpa: float
    max_abs_error_mpa: float
    mean_pred_mpa: float
    mean_obs_mpa: float

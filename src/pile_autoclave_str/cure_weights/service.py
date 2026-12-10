"""Micro-batch strength gradient accumulation, global norm clipping, and LR decay."""

from __future__ import annotations

import math
from typing import Sequence

from ..kettle_merge.contracts import MergedKettleStats
from ..slurry_norm.contracts import NormFeatureVector
from ..yard_ckpt.contracts import AutoclaveCurveVersion
from .contracts import (
    DecayScheduleConfig,
    ModelEvaluationMetrics,
    StrengthGradientStep,
    WeightUpdateProposal,
)


class CureWeightOptimizer:
    """Computes deterministic, batch-size-invariant parameter updates for curing curves."""

    def __init__(self, config: DecayScheduleConfig | None = None) -> None:
        self._cfg = config or DecayScheduleConfig()

    @property
    def config(self) -> DecayScheduleConfig:
        return self._cfg

    def compute_learning_rate(self, base_lr: float, step_index: int) -> float:
        """Compute step-size strictly as a function of base_lr and monotonic step_index."""
        if base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        step = max(0, int(step_index))
        kind = self._cfg.schedule_kind

        if kind == "inverse_sqrt":
            lr = base_lr / math.sqrt(1.0 + self._cfg.decay_rate * step)
        elif kind == "exponential":
            lr = base_lr * math.exp(-self._cfg.decay_rate * step)
        elif kind == "cosine":
            horizon = max(1, self._cfg.cosine_horizon)
            progress = min(step, horizon) / horizon
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = self._cfg.min_lr + (base_lr - self._cfg.min_lr) * cosine_factor
        else:
            raise ValueError(f"Unsupported decay schedule kind: {kind}")

        return max(self._cfg.min_lr, lr)

    def clip_global_gradient(
        self,
        grad_w: Sequence[float],
        grad_b: float,
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        """Clip the full aggregated gradient vector by global L2 norm."""
        sq_terms = [float(g) * float(g) for g in grad_w]
        sq_terms.append(float(grad_b) * float(grad_b))
        pre_norm = math.sqrt(math.fsum(sq_terms))
        cap = self._cfg.max_grad_norm

        if cap <= 0.0 or pre_norm <= cap or pre_norm == 0.0:
            return tuple(float(g) for g in grad_w), float(grad_b), pre_norm, pre_norm, False

        scale = cap / pre_norm
        clipped_w = tuple(float(g) * scale for g in grad_w)
        clipped_b = float(grad_b) * scale
        post_sq = [g * g for g in clipped_w] + [clipped_b * clipped_b]
        post_norm = math.sqrt(math.fsum(post_sq))
        return clipped_w, clipped_b, pre_norm, post_norm, True

    def propose_update(
        self,
        curve: AutoclaveCurveVersion,
        merged: MergedKettleStats,
    ) -> WeightUpdateProposal:
        """Build a ridge-regularized, clipped parameter update from merged kettle stats."""
        if len(curve.weights) != len(merged.mean_grad_w):
            raise ValueError("Curve weight dimension does not match merged gradient dimension")

        lr = self.compute_learning_rate(curve.base_lr, curve.step_index)

        if merged.valid_count == 0 or merged.effective_weight_sum <= 0.0:
            zero_grad = (0.0,) * len(curve.weights)
            step = StrengthGradientStep(
                raw_grad_w=zero_grad,
                raw_grad_b=0.0,
                clipped_grad_w=zero_grad,
                clipped_grad_b=0.0,
                pre_clip_norm=0.0,
                post_clip_norm=0.0,
                was_clipped=False,
                effective_lr=lr,
                step_index=curve.step_index,
            )
            return WeightUpdateProposal(
                source_version=curve.version,
                source_revision_token=curve.revision_token,
                next_step_index=curve.step_index,
                new_weights=curve.weights,
                new_bias_mpa=curve.bias_mpa,
                weight_delta_l2=0.0,
                bias_delta_mpa=0.0,
                gradient_step=step,
                valid_pile_count=0,
                empty_rack_count=merged.empty_count,
                quarantined_count=merged.quarantined_count,
                rmse_mpa=0.0,
            )

        l2 = self._cfg.l2_lambda
        raw_grad_w = tuple(
            float(g) + l2 * float(w)
            for g, w in zip(merged.mean_grad_w, curve.weights)
        )
        raw_grad_b = float(merged.mean_grad_b)

        clipped_w, clipped_b, pre_norm, post_norm, was_clipped = self.clip_global_gradient(
            raw_grad_w,
            raw_grad_b,
        )

        new_weights = tuple(
            float(w) - lr * g
            for w, g in zip(curve.weights, clipped_w)
        )
        raw_bias_delta = -lr * clipped_b
        max_b = self._cfg.max_bias_step_mpa
        if raw_bias_delta > max_b:
            bias_delta = max_b
        elif raw_bias_delta < -max_b:
            bias_delta = -max_b
        else:
            bias_delta = raw_bias_delta
        new_bias = float(curve.bias_mpa) + bias_delta

        weight_diffs = [nw - ow for nw, ow in zip(new_weights, curve.weights)]
        weight_delta_l2 = math.sqrt(math.fsum(d * d for d in weight_diffs))

        step = StrengthGradientStep(
            raw_grad_w=raw_grad_w,
            raw_grad_b=raw_grad_b,
            clipped_grad_w=clipped_w,
            clipped_grad_b=clipped_b,
            pre_clip_norm=pre_norm,
            post_clip_norm=post_norm,
            was_clipped=was_clipped,
            effective_lr=lr,
            step_index=curve.step_index,
        )
        return WeightUpdateProposal(
            source_version=curve.version,
            source_revision_token=curve.revision_token,
            next_step_index=curve.step_index + 1,
            new_weights=new_weights,
            new_bias_mpa=new_bias,
            weight_delta_l2=weight_delta_l2,
            bias_delta_mpa=bias_delta,
            gradient_step=step,
            valid_pile_count=merged.valid_count,
            empty_rack_count=merged.empty_count,
            quarantined_count=merged.quarantined_count,
            rmse_mpa=merged.rmse_mpa,
        )

    def evaluate_vectors(
        self,
        vectors: Sequence[NormFeatureVector],
        weights: Sequence[float],
        bias_mpa: float,
    ) -> ModelEvaluationMetrics:
        """Evaluate predictive fit on active pile vectors in canonical sorted order."""
        active = [vec for vec in vectors if vec.is_active and vec.mask_weight > 0.0]
        if not active:
            return ModelEvaluationMetrics(
                valid_count=0,
                mae_mpa=0.0,
                rmse_mpa=0.0,
                max_abs_error_mpa=0.0,
                mean_pred_mpa=0.0,
                mean_obs_mpa=0.0,
            )
        active.sort(key=lambda vec: vec.canonical_key)
        abs_errors: list[float] = []
        sq_errors: list[float] = []
        preds: list[float] = []
        obs: list[float] = []
        for vec in active:
            pred = float(bias_mpa) + math.fsum(w * x for w, x in zip(weights, vec.features))
            err = abs(pred - vec.target_mpa)
            abs_errors.append(err)
            sq_errors.append(err * err)
            preds.append(pred)
            obs.append(vec.target_mpa)
        count = len(active)
        return ModelEvaluationMetrics(
            valid_count=count,
            mae_mpa=math.fsum(abs_errors) / count,
            rmse_mpa=math.sqrt(math.fsum(sq_errors) / count),
            max_abs_error_mpa=max(abs_errors),
            mean_pred_mpa=math.fsum(preds) / count,
            mean_obs_mpa=math.fsum(obs) / count,
        )

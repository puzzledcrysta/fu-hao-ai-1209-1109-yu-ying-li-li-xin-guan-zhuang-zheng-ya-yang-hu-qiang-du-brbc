"""Contracts for exact fixed-radix multi-rack shard reduction and parity checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


FIXED_GRAD_RADIX: int = 10**12
FIXED_WEIGHT_RADIX: int = 10**9
DIGEST_MODULUS: int = 1 << 128


@dataclass(frozen=True)
class CanonicalKeyDigest:
    """Order-invariant algebraic digest over canonical (autoclave_id, rack_slot, cure_ts) keys."""

    xor_hash: int = 0
    sum_hash: int = 0
    key_count: int = 0

    def hex_digest(self) -> str:
        return f"{self.xor_hash:032x}:{self.sum_hash:032x}:{self.key_count}"


@dataclass(frozen=True)
class ShardAccumulator:
    """Associative and commutative fixed-point integer accumulator for one rack shard."""

    dim: int
    valid_count: int
    empty_count: int
    quarantined_count: int
    total_weight_q: int
    grad_w_sum_q: tuple[int, ...]
    grad_b_sum_q: int
    sq_err_sum_q: int
    pred_sum_q: int
    obs_sum_q: int
    feat_sum_q: tuple[int, ...]
    max_abs_residual_q: int
    key_digest: CanonicalKeyDigest

    @classmethod
    def zero(cls, dim: int = 6) -> ShardAccumulator:
        return cls(
            dim, 0, 0, 0, 0, (0,) * dim, 0, 0, 0, 0, (0,) * dim, 0, CanonicalKeyDigest()
        )


@dataclass(frozen=True)
class MergedKettleStats:
    """Finalized IEEE-754 metrics and exact mean gradients from a merged shard tree."""

    valid_count: int
    empty_count: int
    quarantined_count: int
    effective_weight_sum: float
    mean_grad_w: tuple[float, ...]
    mean_grad_b: float
    mean_pred_mpa: float
    mean_obs_mpa: float
    rmse_mpa: float
    max_abs_residual_mpa: float
    mean_features: tuple[float, ...]
    canonical_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mean_grad_w"] = list(self.mean_grad_w)
        data["mean_features"] = list(self.mean_features)
        return data


@dataclass(frozen=True)
class ReductionParityReport:
    """Comparison summary verifying numerical equivalence between two reduction paths."""

    is_exact: bool
    max_grad_diff: float
    bias_grad_diff: float
    rmse_diff: float
    digest_match: bool
    left_digest: str
    right_digest: str

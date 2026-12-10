"""Deterministic fixed-radix multi-rack shard reduction guaranteeing 5-mode parity."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from ..slurry_norm.contracts import NormFeatureVector, NormalizedRackBatch
from .contracts import (
    DIGEST_MODULUS,
    FIXED_GRAD_RADIX,
    FIXED_WEIGHT_RADIX,
    CanonicalKeyDigest,
    MergedKettleStats,
    ReductionParityReport,
    ShardAccumulator,
)


def _quantize(value: float, radix: int) -> int:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value encountered during reduction: {value}")
    return int(round(value * radix))


def _hash_canonical_key(key: tuple[str, str, int]) -> int:
    payload = f"{key[0]}|{key[1]}|{key[2]}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], byteorder="big", signed=False)


class DeterministicKettleReducer:
    """Reduces normalized curing micro-batches into order- and split-invariant statistics."""

    def __init__(self, feature_dim: int = 6) -> None:
        self._dim = int(feature_dim)

    def predict_vector(self, vector: NormFeatureVector, weights: Sequence[float], bias_mpa: float) -> float:
        """Compute deterministic linear early compressive strength prediction for one pile."""
        if not vector.is_active:
            return 0.0
        if len(vector.features) != len(weights):
            raise ValueError("Feature vector dimension mismatch against model weights")
        return float(bias_mpa) + math.fsum(float(w) * float(x) for w, x in zip(weights, vector.features))

    def accumulate_vectors(
        self,
        vectors: Sequence[NormFeatureVector],
        weights: Sequence[float],
        bias_mpa: float,
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
    ) -> ShardAccumulator:
        """Accumulate a sequence of normalized pile vectors into an exact integer shard."""
        dim = len(weights)
        if dim != self._dim:
            raise ValueError(f"Expected {self._dim} weights, received {dim}")

        valid_count = empty_count = quarantined_count = total_weight_q = 0
        grad_w_q = [0] * dim
        feat_sum_q = [0] * dim
        grad_b_q = sq_err_q = pred_sum_q = obs_sum_q = max_abs_res_q = 0
        xor_h = sum_h = key_count = 0

        for vec in vectors:
            if not vec.is_active or vec.mask_weight <= 0.0:
                empty_count += 1
                continue
            judge_w = 1.0 if sample_weights is None else float(sample_weights.get(vec.canonical_key, 1.0))
            if judge_w <= 0.0:
                quarantined_count += 1
                continue
            eff_w = float(vec.mask_weight) * judge_w
            w_q = _quantize(eff_w, FIXED_WEIGHT_RADIX)
            if w_q <= 0:
                quarantined_count += 1
                continue

            pred = self.predict_vector(vec, weights, bias_mpa)
            residual = pred - vec.target_mpa
            valid_count += 1
            total_weight_q += w_q
            grad_b_q += _quantize(eff_w * residual, FIXED_GRAD_RADIX)
            sq_err_q += _quantize(eff_w * residual * residual, FIXED_GRAD_RADIX)
            pred_sum_q += _quantize(eff_w * pred, FIXED_GRAD_RADIX)
            obs_sum_q += _quantize(eff_w * vec.target_mpa, FIXED_GRAD_RADIX)
            abs_res_q = abs(_quantize(residual, FIXED_GRAD_RADIX))
            if abs_res_q > max_abs_res_q:
                max_abs_res_q = abs_res_q

            for j in range(dim):
                xj = vec.features[j]
                grad_w_q[j] += _quantize(eff_w * residual * xj, FIXED_GRAD_RADIX)
                feat_sum_q[j] += _quantize(eff_w * xj, FIXED_GRAD_RADIX)

            key_hash = _hash_canonical_key(vec.canonical_key)
            xor_h ^= key_hash
            sum_h = (sum_h + key_hash) % DIGEST_MODULUS
            key_count += 1

        return ShardAccumulator(
            dim, valid_count, empty_count, quarantined_count, total_weight_q,
            tuple(grad_w_q), grad_b_q, sq_err_q, pred_sum_q, obs_sum_q,
            tuple(feat_sum_q), max_abs_res_q, CanonicalKeyDigest(xor_h, sum_h, key_count),
        )

    def accumulate_batch(
        self,
        batch: NormalizedRackBatch,
        weights: Sequence[float],
        bias_mpa: float,
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
    ) -> ShardAccumulator:
        """Accumulate a single normalized micro-batch into a ShardAccumulator."""
        return self.accumulate_vectors(batch.vectors, weights, bias_mpa, sample_weights=sample_weights)

    def merge_two(self, left: ShardAccumulator, right: ShardAccumulator) -> ShardAccumulator:
        """Associatively and commutatively combine two rack shard accumulators."""
        if left.dim != right.dim:
            raise ValueError(f"Dimension mismatch in shard merge: {left.dim} vs {right.dim}")
        return ShardAccumulator(
            left.dim,
            left.valid_count + right.valid_count,
            left.empty_count + right.empty_count,
            left.quarantined_count + right.quarantined_count,
            left.total_weight_q + right.total_weight_q,
            tuple(a + b for a, b in zip(left.grad_w_sum_q, right.grad_w_sum_q)),
            left.grad_b_sum_q + right.grad_b_sum_q,
            left.sq_err_sum_q + right.sq_err_sum_q,
            left.pred_sum_q + right.pred_sum_q,
            left.obs_sum_q + right.obs_sum_q,
            tuple(a + b for a, b in zip(left.feat_sum_q, right.feat_sum_q)),
            max(left.max_abs_residual_q, right.max_abs_residual_q),
            CanonicalKeyDigest(
                left.key_digest.xor_hash ^ right.key_digest.xor_hash,
                (left.key_digest.sum_hash + right.key_digest.sum_hash) % DIGEST_MODULUS,
                left.key_digest.key_count + right.key_digest.key_count,
            ),
        )

    def merge_many(self, accumulators: Iterable[ShardAccumulator]) -> ShardAccumulator:
        """Fold an arbitrary stream of shard accumulators in O(1) memory."""
        total = ShardAccumulator.zero(self._dim)
        for acc in accumulators:
            total = self.merge_two(total, acc)
        return total

    def reduce_batches(
        self,
        batches: Iterable[NormalizedRackBatch],
        weights: Sequence[float],
        bias_mpa: float,
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
    ) -> MergedKettleStats:
        """Stream-reduce normalized micro-batches and finalize into MergedKettleStats."""
        total = ShardAccumulator.zero(len(weights))
        for batch in batches:
            total = self.merge_two(total, self.accumulate_batch(batch, weights, bias_mpa, sample_weights=sample_weights))
        return self.finalize(total)

    def reduce_sharded_by_autoclave(
        self,
        batches: Sequence[NormalizedRackBatch],
        weights: Sequence[float],
        bias_mpa: float,
        sample_weights: Mapping[tuple[str, str, int], float] | None = None,
    ) -> MergedKettleStats:
        """Partition vectors by autoclave_id shard, reduce per shard, and tree-merge."""
        shards: dict[str, list[NormFeatureVector]] = {}
        for batch in batches:
            for vec in batch.vectors:
                shards.setdefault(vec.autoclave_id, []).append(vec)
        shard_accs = [
            self.accumulate_vectors(shards[ac_id], weights, bias_mpa, sample_weights=sample_weights)
            for ac_id in sorted(shards)
        ]
        return self.finalize(self.merge_many(shard_accs))

    def finalize(self, acc: ShardAccumulator) -> MergedKettleStats:
        """Convert exact fixed-point integer accumulators into final floating-point stats."""
        if acc.valid_count == 0 or acc.total_weight_q == 0:
            return MergedKettleStats(
                0, acc.empty_count, acc.quarantined_count, 0.0,
                (0.0,) * acc.dim, 0.0, 0.0, 0.0, 0.0, 0.0, (0.0,) * acc.dim,
                acc.key_digest.hex_digest(),
            )
        ratio = FIXED_WEIGHT_RADIX / FIXED_GRAD_RADIX
        tw = acc.total_weight_q
        mse = max(0.0, (acc.sq_err_sum_q * ratio) / tw)
        return MergedKettleStats(
            acc.valid_count,
            acc.empty_count,
            acc.quarantined_count,
            tw / FIXED_WEIGHT_RADIX,
            tuple((g_q * ratio) / tw for g_q in acc.grad_w_sum_q),
            (acc.grad_b_sum_q * ratio) / tw,
            (acc.pred_sum_q * ratio) / tw,
            (acc.obs_sum_q * ratio) / tw,
            math.sqrt(mse),
            acc.max_abs_residual_q / FIXED_GRAD_RADIX,
            tuple((f_q * ratio) / tw for f_q in acc.feat_sum_q),
            acc.key_digest.hex_digest(),
        )

    def compare_parity(
        self, left: MergedKettleStats, right: MergedKettleStats, tol: float = 1e-12
    ) -> ReductionParityReport:
        """Check whether two reduction executions achieved bit-exact or within-tolerance parity."""
        max_g = max((abs(a - b) for a, b in zip(left.mean_grad_w, right.mean_grad_w)), default=0.0)
        b_diff = abs(left.mean_grad_b - right.mean_grad_b)
        r_diff = abs(left.rmse_mpa - right.rmse_mpa)
        d_match = left.canonical_digest == right.canonical_digest
        exact = d_match and max_g <= tol and b_diff <= tol and r_diff <= tol and left.valid_count == right.valid_count
        return ReductionParityReport(exact, max_g, b_diff, r_diff, d_match, left.canonical_digest, right.canonical_digest)

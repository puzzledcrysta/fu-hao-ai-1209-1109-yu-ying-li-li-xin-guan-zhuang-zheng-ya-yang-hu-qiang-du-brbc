"""Autoclave curing rack intake validation, window filtering, and micro-batch slicing."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    IntakeFilterPolicy,
    IntakeReceipt,
    PileRackSample,
    RackMicroBatch,
    RackValidationError,
)

_REQUIRED_FIELDS: tuple[str, ...] = (
    "autoclave_id", "rack_slot", "water_binder_ratio", "silica_flour_pct",
    "centrifuge_rpm", "steam_pressure_mpa", "soak_temp_c", "soak_hours",
    "early_strength_mpa", "pile_mass_kg", "is_empty_rack", "cure_ts",
)


class RackIntakePipeline:
    """Validates, filters, masks, and slices autoclave rack curing observations."""

    def __init__(self, default_policy: IntakeFilterPolicy | None = None) -> None:
        self._default_policy = default_policy or IntakeFilterPolicy()

    def parse_record(self, payload: Mapping[str, object] | PileRackSample) -> PileRackSample:
        """Convert a mapping or existing sample into a validated PileRackSample."""
        if isinstance(payload, PileRackSample):
            return self._validate_sample(payload)
        missing = [f for f in _REQUIRED_FIELDS if f not in payload]
        if missing:
            raise RackValidationError(f"Missing required rack fields: {', '.join(missing)}")
        try:
            raw_empty = payload["is_empty_rack"]
            if isinstance(raw_empty, bool):
                is_empty = raw_empty
            elif isinstance(raw_empty, (int, float)):
                is_empty = bool(raw_empty)
            elif isinstance(raw_empty, str):
                is_empty = raw_empty.strip().lower() in {"1", "true", "yes"}
            else:
                raise RackValidationError("is_empty_rack must be boolean-compatible")
            sample = PileRackSample(
                str(payload["autoclave_id"]).strip(),
                str(payload["rack_slot"]).strip(),
                float(payload["water_binder_ratio"]),
                float(payload["silica_flour_pct"]),
                float(payload["centrifuge_rpm"]),
                float(payload["steam_pressure_mpa"]),
                float(payload["soak_temp_c"]),
                float(payload["soak_hours"]),
                float(payload["early_strength_mpa"]),
                float(payload["pile_mass_kg"]),
                is_empty,
                int(payload["cure_ts"]),
            )
        except (TypeError, ValueError) as exc:
            raise RackValidationError(f"Invalid numeric field in rack payload: {exc}") from exc
        return self._validate_sample(sample)

    def _validate_sample(self, sample: PileRackSample) -> PileRackSample:
        if not sample.autoclave_id or not sample.rack_slot:
            raise RackValidationError("autoclave_id and rack_slot must be non-empty")
        if sample.cure_ts < 0:
            raise RackValidationError("cure_ts must be non-negative")
        if not math.isfinite(sample.pile_mass_kg):
            raise RackValidationError("pile_mass_kg must be finite")
        if not sample.effective_empty and not math.isfinite(sample.early_strength_mpa):
            raise RackValidationError("early_strength_mpa must be finite for non-empty rack")
        if sample.pile_mass_kg <= 0.0 and not sample.is_empty_rack:
            return PileRackSample(
                sample.autoclave_id, sample.rack_slot, sample.water_binder_ratio,
                sample.silica_flour_pct, sample.centrifuge_rpm, sample.steam_pressure_mpa,
                sample.soak_temp_c, sample.soak_hours, 0.0, 0.0, True, sample.cure_ts,
            )
        return sample

    def build_empty_pad(self, autoclave_id: str, slot_index: int, cure_ts: int) -> PileRackSample:
        """Create a tagged empty-rack padding slot contributing exact zero."""
        return PileRackSample(
            autoclave_id, f"PAD-{slot_index:04d}", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, cure_ts
        )

    def ingest_and_slice(
        self,
        raw_records: Iterable[Mapping[str, object] | PileRackSample],
        policy: IntakeFilterPolicy | None = None,
        shard_by_autoclave: bool = False,
    ) -> tuple[list[RackMicroBatch], IntakeReceipt]:
        """Screen raw curing records by window/validity and slice into micro-batches."""
        cfg = policy or self._default_policy
        if cfg.micro_batch_size <= 0:
            raise RackValidationError("micro_batch_size must be positive")

        total_received = excluded_future = excluded_stale = excluded_duplicate = excluded_invalid = 0
        rejected_keys: list[str] = []
        seen_keys: set[tuple[str, str, int]] = set()
        accepted: list[PileRackSample] = []

        for item in raw_records:
            total_received += 1
            try:
                sample = self.parse_record(item)
            except RackValidationError:
                excluded_invalid += 1
                rejected_keys.append(f"invalid@{total_received}")
                continue
            key_str = f"{sample.autoclave_id}:{sample.rack_slot}:{sample.cure_ts}"
            if cfg.cutoff_ts is not None and sample.cure_ts > cfg.cutoff_ts:
                excluded_future += 1
                rejected_keys.append(key_str)
                continue
            if sample.cure_ts < cfg.min_cure_ts:
                excluded_stale += 1
                rejected_keys.append(key_str)
                continue
            if not sample.effective_empty and not (
                cfg.min_early_strength_mpa <= sample.early_strength_mpa <= cfg.max_early_strength_mpa
            ):
                excluded_invalid += 1
                rejected_keys.append(key_str)
                continue
            if cfg.deduplicate_keys and not sample.effective_empty:
                if sample.canonical_key in seen_keys:
                    excluded_duplicate += 1
                    continue
                seen_keys.add(sample.canonical_key)
            accepted.append(sample)

        batches = (
            self._slice_by_autoclave(accepted, cfg)
            if shard_by_autoclave
            else self._slice_contiguous(accepted, cfg, shard_id="ALL")
        )
        receipt = IntakeReceipt(
            total_received=total_received,
            accepted_valid=sum(b.valid_count for b in batches),
            accepted_empty=sum(b.empty_count for b in batches),
            excluded_future=excluded_future,
            excluded_stale=excluded_stale,
            excluded_duplicate=excluded_duplicate,
            excluded_invalid=excluded_invalid,
            micro_batch_count=len(batches),
            batch_digest=self.compute_canonical_digest(accepted),
            rejected_keys=tuple(rejected_keys[:32]),
        )
        return batches, receipt

    def _slice_contiguous(
        self, samples: Sequence[PileRackSample], cfg: IntakeFilterPolicy, shard_id: str, start_index: int = 0
    ) -> list[RackMicroBatch]:
        if not samples:
            return []
        batches: list[RackMicroBatch] = []
        step = cfg.micro_batch_size
        batch_idx = start_index
        for offset in range(0, len(samples), step):
            chunk = list(samples[offset : offset + step])
            if cfg.pad_tail_with_empty and len(chunk) < step:
                pad_ts = cfg.cutoff_ts if cfg.cutoff_ts is not None else chunk[-1].cure_ts
                for p_idx in range(step - len(chunk)):
                    chunk.append(self.build_empty_pad(chunk[-1].autoclave_id, batch_idx * step + p_idx, pad_ts))
            mask = tuple(not rec.effective_empty for rec in chunk)
            valid_count = sum(1 for flag in mask if flag)
            batches.append(RackMicroBatch(batch_idx, shard_id, tuple(chunk), mask, valid_count, len(chunk) - valid_count))
            batch_idx += 1
        return batches

    def _slice_by_autoclave(self, samples: Sequence[PileRackSample], cfg: IntakeFilterPolicy) -> list[RackMicroBatch]:
        grouped: dict[str, list[PileRackSample]] = {}
        for sample in samples:
            grouped.setdefault(sample.autoclave_id, []).append(sample)
        batches: list[RackMicroBatch] = []
        next_idx = 0
        for ac_id in sorted(grouped):
            sub = self._slice_contiguous(grouped[ac_id], cfg, shard_id=ac_id, start_index=next_idx)
            batches.extend(sub)
            next_idx += len(sub)
        return batches

    def compute_canonical_digest(self, samples: Sequence[PileRackSample]) -> str:
        """Compute an order-invariant, empty-rack-invariant digest of valid curing records."""
        valid = sorted((rec for rec in samples if not rec.effective_empty), key=lambda r: r.canonical_key)
        hasher = hashlib.sha256()
        for r in valid:
            line = (
                f"{r.autoclave_id}|{r.rack_slot}|{r.cure_ts}|{r.water_binder_ratio:.8f}|"
                f"{r.silica_flour_pct:.8f}|{r.centrifuge_rpm:.8f}|{r.steam_pressure_mpa:.8f}|"
                f"{r.soak_temp_c:.8f}|{r.soak_hours:.8f}|{r.early_strength_mpa:.8f}|{r.pile_mass_kg:.6f}\n"
            )
            hasher.update(line.encode("utf-8"))
        return hasher.hexdigest()[:24]

"""Data contracts for autoclave curing rack sampling and micro-batch slicing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


FEATURE_NAMES: tuple[str, ...] = (
    "water_binder_ratio",
    "silica_flour_pct",
    "centrifuge_rpm",
    "steam_pressure_mpa",
    "soak_temp_c",
    "soak_hours",
)


class RackValidationError(ValueError):
    """Raised when an incoming curing rack payload violates structural contracts."""


@dataclass(frozen=True)
class PileRackSample:
    """Single prestressed spun concrete pile curing observation on an autoclave rack."""

    autoclave_id: str
    rack_slot: str
    water_binder_ratio: float
    silica_flour_pct: float
    centrifuge_rpm: float
    steam_pressure_mpa: float
    soak_temp_c: float
    soak_hours: float
    early_strength_mpa: float
    pile_mass_kg: float
    is_empty_rack: bool
    cure_ts: int

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.autoclave_id, self.rack_slot, self.cure_ts)

    @property
    def effective_empty(self) -> bool:
        return self.is_empty_rack or self.pile_mass_kg <= 0.0

    def raw_feature_tuple(self) -> tuple[float, ...]:
        return (
            self.water_binder_ratio, self.silica_flour_pct, self.centrifuge_rpm,
            self.steam_pressure_mpa, self.soak_temp_c, self.soak_hours,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntakeFilterPolicy:
    """Rules controlling temporal window cutoff, empty-rack padding, and slicing."""

    cutoff_ts: int | None = None
    min_cure_ts: int = 0
    micro_batch_size: int = 16
    pad_tail_with_empty: bool = False
    deduplicate_keys: bool = True
    max_early_strength_mpa: float = 160.0
    min_early_strength_mpa: float = 0.0


@dataclass(frozen=True)
class RackMicroBatch:
    """A sliced micro-batch of curing rack records with explicit active masks."""

    batch_index: int
    shard_id: str
    samples: tuple[PileRackSample, ...]
    active_mask: tuple[bool, ...]
    valid_count: int
    empty_count: int


@dataclass(frozen=True)
class IntakeReceipt:
    """Summary emitted after intake screening and micro-batch partitioning."""

    total_received: int
    accepted_valid: int
    accepted_empty: int
    excluded_future: int
    excluded_stale: int
    excluded_duplicate: int
    excluded_invalid: int
    micro_batch_count: int
    batch_digest: str
    rejected_keys: tuple[str, ...] = field(default_factory=tuple)

"""Pairwise margin gradient accumulator with L2 clipping and rollback fencing."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
import math
from typing import Iterable

from hydrofoil_wing_rank.aoa_rank_accum.contracts import (
    AoAAccumConfig,
    StagedGradientSummary,
    WeightUpdateSnapshot,
)
from hydrofoil_wing_rank.wing_shard_scorer.contracts import RankedFoilEntry

_QUANT_12 = Decimal("0.000000000001")
_WEIGHT_DIM = 5


def _to_frac(value: float) -> Fraction:
    return Fraction(Decimal(f"{float(value):.12f}"))


def _frac_to_float_12(value: Fraction) -> float:
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return float(dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))


def _l2_norm_decimal(vec: list[Fraction]) -> Decimal:
    sq_sum = Fraction(0)
    for item in vec:
        sq_sum += item * item
    if sq_sum <= 0:
        return Decimal("0")
    with localcontext() as ctx:
        ctx.prec = 34
        dec_sq = Decimal(sq_sum.numerator) / Decimal(sq_sum.denominator)
        return dec_sq.sqrt()


class AoARankAccumulator:
    """Accumulates exact pairwise margin gradients across micro-batches."""

    def __init__(
        self,
        initial_weights: tuple[float, float, float, float, float] = (
            0.42,
            0.18,
            0.22,
            0.12,
            0.35,
        ),
        config: AoAAccumConfig | None = None,
        version_epoch: int = 0,
    ) -> None:
        self._config = config or AoAAccumConfig()
        self._config.validate()
        if len(initial_weights) != _WEIGHT_DIM:
            raise ValueError("initial_weights must have length 5")
        self._weights: list[Fraction] = [_to_frac(w) for w in initial_weights]
        self._version_epoch = int(version_epoch)
        self._step_index = 0
        self._staged_by_batch: dict[str, list[RankedFoilEntry]] = {}
        # Memoized exact gradient for the current staged buffer; invalidated
        # whenever staging, retraction, rollback, or an update mutates state.
        self._cached_gradient: tuple[list[Fraction], int, int] | None = None

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def current_weights(self) -> tuple[float, float, float, float, float]:
        vals = tuple(_frac_to_float_12(w) for w in self._weights)
        return (vals[0], vals[1], vals[2], vals[3], vals[4])

    def staged_batch_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._staged_by_batch.keys()))

    def stage_entries(
        self,
        entries: Iterable[RankedFoilEntry],
        batch_key: str,
        version_epoch: int,
    ) -> int:
        """Stage ranked candidates for pairwise gradient accumulation."""
        if int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"version fence rejected epoch={version_epoch}, active={self._version_epoch}"
            )
        items = list(entries)
        if not items:
            return 0
        bucket = self._staged_by_batch.setdefault(batch_key, [])
        bucket.extend(items)
        self._cached_gradient = None
        return len(items)

    def retract_batch(self, batch_key: str) -> int:
        """Remove staged entries belonging to a revoked batch."""
        removed = self._staged_by_batch.pop(batch_key, [])
        if removed:
            self._cached_gradient = None
        return len(removed)

    def rollback_to_version(
        self,
        new_version_epoch: int,
        restored_weights: tuple[float, float, float, float, float],
        restored_step_index: int = 0,
    ) -> int:
        """Atomically wipe staged buffers, restore weights, and advance fence."""
        if len(restored_weights) != _WEIGHT_DIM:
            raise ValueError("restored_weights must have length 5")
        wiped_count = sum(len(v) for v in self._staged_by_batch.values())
        self._staged_by_batch.clear()
        self._cached_gradient = None
        self._weights = [_to_frac(w) for w in restored_weights]
        self._version_epoch = int(new_version_epoch)
        self._step_index = max(0, int(restored_step_index))
        return wiped_count

    def _canonical_staged_entries(self) -> list[RankedFoilEntry]:
        dedup: dict[tuple[str, str, int, str], RankedFoilEntry] = {}
        for b_key in sorted(self._staged_by_batch.keys()):
            for entry in self._staged_by_batch[b_key]:
                key = (entry.race_class, entry.foil_sku, entry.query_seq, entry.query_id)
                dedup[key] = entry
        return [dedup[k] for k in sorted(dedup.keys())]

    def _compute_exact_gradients(self) -> tuple[list[Fraction], int, int]:
        entries = self._canonical_staged_entries()
        grouped: dict[tuple[str, str], list[RankedFoilEntry]] = {}
        for entry in entries:
            grouped.setdefault((entry.query_id, entry.race_class), []).append(entry)

        margin_frac = _to_frac(self._config.margin)
        min_gap_frac = _to_frac(self._config.min_relevance_gap)
        grad_sum = [Fraction(0) for _ in range(_WEIGHT_DIM)]
        total_pairs = 0
        active_pairs = 0

        for group_key in sorted(grouped.keys()):
            members = grouped[group_key]
            # Pre-convert rational inputs once per entry so the O(n^2) pair
            # loop reuses them instead of rebuilding Decimals/Fractions.
            prepared = [
                (
                    entry,
                    _to_frac(entry.label_relevance),
                    Fraction(Decimal(entry.score_exact_str)),
                    tuple(_to_frac(v) for v in entry.feature_vector),
                )
                for entry in members
            ]
            count = len(prepared)
            for i in range(count):
                first, f_rel, _score_w, _vec_w = prepared[i]
                for j in range(i + 1, count):
                    second, s_rel, score_l, vec_l = prepared[j]
                    rel_diff = f_rel - s_rel
                    if abs(rel_diff) < min_gap_frac:
                        continue
                    if rel_diff > 0:
                        win_vec, win_score_frac = _vec_w, prepared[i][2]
                        lose_vec, lose_score_frac = vec_l, score_l
                    else:
                        win_vec, win_score_frac = vec_l, score_l
                        lose_vec, lose_score_frac = _vec_w, prepared[i][2]
                    total_pairs += 1
                    hinge = margin_frac - (win_score_frac - lose_score_frac)
                    if hinge > 0:
                        active_pairs += 1
                        for dim in range(_WEIGHT_DIM):
                            grad_sum[dim] -= win_vec[dim] - lose_vec[dim]

        if total_pairs > 0:
            denom = Fraction(total_pairs)
            grad_avg = [g / denom for g in grad_sum]
        else:
            grad_avg = grad_sum
        return grad_avg, total_pairs, active_pairs

    def _clip_gradient(
        self, grad: list[Fraction]
    ) -> tuple[list[Fraction], float, float, bool]:
        raw_norm_dec = _l2_norm_decimal(grad)
        raw_norm = float(raw_norm_dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))
        clip_limit = Decimal(f"{self._config.l2_clip_norm:.12f}")
        if raw_norm_dec <= clip_limit or raw_norm_dec == 0:
            return grad, raw_norm, raw_norm, False
        with localcontext() as ctx:
            ctx.prec = 34
            scale_dec = (clip_limit / raw_norm_dec).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        scale_frac = Fraction(scale_dec)
        clipped = [g * scale_frac for g in grad]
        clipped_norm = float(
            _l2_norm_decimal(clipped).quantize(_QUANT_12, rounding=ROUND_HALF_EVEN)
        )
        return clipped, raw_norm, clipped_norm, True

    def _compute_exact_gradients_cached(self) -> tuple[list[Fraction], int, int]:
        if self._cached_gradient is None:
            grad, total_pairs, active_pairs = self._compute_exact_gradients()
            self._cached_gradient = (grad, total_pairs, active_pairs)
        grad, total_pairs, active_pairs = self._cached_gradient
        return list(grad), total_pairs, active_pairs

    def summarize_staged(self) -> StagedGradientSummary:
        """Inspect staged pairwise gradients without modifying weights."""
        grad, total_pairs, active_pairs = self._compute_exact_gradients_cached()
        clipped, raw_norm, clipped_norm, was_clipped = self._clip_gradient(grad)
        grad_floats = tuple(_frac_to_float_12(g) for g in clipped)
        return StagedGradientSummary(
            staged_pairs=total_pairs,
            active_margin_pairs=active_pairs,
            staged_batches=self.staged_batch_keys(),
            raw_l2_norm=raw_norm,
            clipped_l2_norm=clipped_norm,
            was_clipped=was_clipped,
            grad_vector=(
                grad_floats[0],
                grad_floats[1],
                grad_floats[2],
                grad_floats[3],
                grad_floats[4],
            ),
            version_epoch=self._version_epoch,
        )

    def apply_staged_update(self, next_version_epoch: int | None = None) -> WeightUpdateSnapshot:
        """Apply clipped pairwise gradient step with regatta decay and clear buffer."""
        grad, total_pairs, _ = self._compute_exact_gradients_cached()
        clipped, raw_norm, clipped_norm, _ = self._clip_gradient(grad)

        decay_denom = 1.0 + self._config.regatta_decay * float(self._step_index)
        eff_lr = float(
            Decimal(f"{self._config.base_lr / decay_denom:.12f}").quantize(
                _QUANT_12, rounding=ROUND_HALF_EVEN
            )
        )
        lr_frac = _to_frac(eff_lr)
        wd_frac = _to_frac(self._config.weight_decay)

        updated: list[Fraction] = []
        for idx in range(_WEIGHT_DIM):
            w_cur = self._weights[idx]
            w_next = w_cur - lr_frac * (clipped[idx] + wd_frac * w_cur)
            # Keep finite quantized rational representation so weights stay compact.
            w_quant = _to_frac(_frac_to_float_12(w_next))
            if not math.isfinite(float(w_quant)):
                raise RuntimeError("non-finite weight update detected")
            updated.append(w_quant)

        self._weights = updated
        self._step_index += 1
        if next_version_epoch is not None:
            self._version_epoch = int(next_version_epoch)
        self._staged_by_batch.clear()
        self._cached_gradient = None

        weights_tuple = self.current_weights
        digest_src = "|".join(f"{w:.12f}" for w in weights_tuple) + f"|{self._step_index}"
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()

        return WeightUpdateSnapshot(
            step_index=self._step_index,
            version_epoch=self._version_epoch,
            effective_lr=eff_lr,
            weights=weights_tuple,
            grad_norm_before_clip=raw_norm,
            grad_norm_after_clip=clipped_norm,
            pairs_used=total_pairs,
            commit_digest=digest,
        )

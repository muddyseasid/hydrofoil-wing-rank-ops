"""Exact Fraction rational micro-batch scorer with deterministic Top-K ranking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
import hashlib
import heapq
from typing import Iterable

from hydrofoil_wing_rank.lift_drag_norm.contracts import NormalizedFoilFeature
from hydrofoil_wing_rank.wing_shard_scorer.contracts import (
    RankedFoilEntry,
    ScoringWeights,
    ShardScoreSummary,
    TopKRankingResult,
)

_QUANT_12 = Decimal("0.000000000001")


def _to_fraction(val: float) -> Fraction:
    return Fraction(Decimal(f"{float(val):.12f}"))


def quantize_fraction_12(val: Fraction) -> str:
    """Quantize an exact rational value to a 12-decimal canonical string."""
    with localcontext() as ctx:
        ctx.prec = 34
        dec = Decimal(val.numerator) / Decimal(val.denominator)
        return str(dec.quantize(_QUANT_12, rounding=ROUND_HALF_EVEN))


class _ReversedText:
    """Wrapper that reverses string ordering for worst-at-root heap keys."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value

    def __lt__(self, other: "_ReversedText") -> bool:
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ReversedText) and self.value == other.value

    def __hash__(self) -> int:
        return hash(("reversed", self.value))


@dataclass
class _ScoredCandidateRecord:
    """Weight-independent candidate record retained rationally per batch.

    Scores are derived at ranking time from the active ``ScoringWeights`` so
    that a forward version/weight change re-scores every retained batch with
    the new policy without re-ingestion, while retraction remains an exact
    rational removal with zero residual drift. The derived score is cached
    per weight epoch to avoid repeated exact rational multiplications.
    """

    feature: NormalizedFoilFeature
    feature_vector: tuple[float, float, float, float, float]
    vector_fractions: tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
    exact_cavitation: Fraction
    cached_score_key: tuple[float, ...] | None = None
    cached_score: Fraction | None = None
    # Previous (weight key, exact score) enabling an exact incremental update.
    prev_score_key: tuple[float, ...] | None = None
    prev_score: Fraction | None = None


class WingShardScorer:
    """Exact rational shard reducer and Top-K ranker with batch retraction."""

    def __init__(self, weights: ScoringWeights | None = None) -> None:
        self._weights = weights or ScoringWeights()
        self._version_epoch = int(self._weights.version_epoch)
        # batch_key -> (ingest_epoch, rational records); confirmed wing
        # observations are facts that survive a policy rollback.
        self._records_by_batch: dict[str, tuple[int, list[_ScoredCandidateRecord]]] = {}
        # shard_id -> incremental exact rational aggregates. Column sums make
        # a weight change an O(N) one-off rebuild while steady-state batches
        # stay O(batch size); per-record exact scores remain available for
        # the deterministic Top-K ordering.
        self._shard_aggregates: dict[int, dict[str, object]] | None = None
        self._weight_frac_cache_key: tuple[float, ...] | None = None
        self._weight_frac_cache: tuple[Fraction, ...] = ()
        self._bias_frac_cache: Fraction = Fraction(0)
        # Exact (delta weights, delta bias) between consecutive weight keys.
        self._delta_from_key: tuple[float, ...] | None = None
        self._delta_fracs: tuple[Fraction, ...] = ()
        self._delta_bias: Fraction = Fraction(0)

    @property
    def weights(self) -> ScoringWeights:
        return self._weights

    @property
    def version_epoch(self) -> int:
        return self._version_epoch

    def _weight_cache_key(self) -> tuple[float, ...]:
        w = self._weights
        return (
            float(w.w_lift_drag),
            float(w.w_chord_camber),
            float(w.w_takeoff_speed),
            float(w.w_shim_angle),
            float(w.w_cavitation_penalty),
            float(w.bias),
        )

    def update_weights(self, new_weights: ScoringWeights) -> None:
        """Replace active preference weights for subsequent scoring rounds."""
        self._weights = new_weights
        self._version_epoch = int(new_weights.version_epoch)

    def reset_for_version(
        self,
        new_version_epoch: int,
        restored_weights: ScoringWeights | None = None,
        retained_epoch: int | None = None,
    ) -> None:
        """Advance the fence and, on rollback, truncate to a retained epoch.

        Rational records from batches ingested at epochs < ``retained_epoch``
        survive so the restored weights re-score exactly the checkpointed
        candidate set; descendant batches (ingest epoch >= checkpoint) are
        dropped. When ``retained_epoch is None`` every record is wiped.
        """
        target = int(new_version_epoch)
        if retained_epoch is None:
            self._records_by_batch.clear()
        else:
            keep_epoch = int(retained_epoch)
            self._records_by_batch = {
                key: (epoch, recs)
                for key, (epoch, recs) in self._records_by_batch.items()
                if epoch < keep_epoch
            }
        self._shard_aggregates = None
        self._version_epoch = target
        if restored_weights is not None:
            self._weights = ScoringWeights.from_tuple(
                restored_weights.as_tuple(),
                bias=restored_weights.bias,
                version_epoch=target,
            )

    def advance_version(
        self,
        next_version_epoch: int,
        new_weights: ScoringWeights | None = None,
    ) -> None:
        """Advance the version fence while retaining all batch records.

        Forward commits accumulate micro-batches under one policy version
        lineage: historical rational records stay online and are re-scored
        with the updated weights, whereas a rollback still uses
        ``reset_for_version`` to wipe everything and reinstall the fence.
        """
        target = int(next_version_epoch)
        if target < self._version_epoch:
            raise ValueError("cannot move version_epoch backward without rollback reset")
        self._version_epoch = target
        if new_weights is not None:
            self._weights = ScoringWeights.from_tuple(
                new_weights.as_tuple(),
                bias=new_weights.bias,
                version_epoch=target,
            )
            # Column-sum aggregates are weight-independent and stay valid;
            # per-record score caches miss on the new weight key and rebuild
            # lazily, while shard sums are re-derived from the column sums.

    def _feature_vector(
        self, feat: NormalizedFoilFeature
    ) -> tuple[float, float, float, float, float]:
        shim_scaled = float(
            Decimal(f"{feat.shim_angle_deg / 6.0:.12f}").quantize(
                _QUANT_12, rounding=ROUND_HALF_EVEN
            )
        )
        return (
            feat.z_lift_drag,
            feat.z_chord_camber,
            -feat.z_takeoff_speed,
            shim_scaled,
            -feat.cavitation_risk,
        )

    def _weight_fractions(self) -> tuple[tuple[Fraction, ...], Fraction]:
        """Return cached exact rational weight vector and bias, plus deltas."""
        key = self._weight_cache_key()
        if self._weight_frac_cache_key != key:
            w = self._weights
            new_fracs = (
                _to_fraction(w.w_lift_drag),
                _to_fraction(w.w_chord_camber),
                _to_fraction(w.w_takeoff_speed),
                _to_fraction(w.w_shim_angle),
                _to_fraction(w.w_cavitation_penalty),
            )
            new_bias = _to_fraction(w.bias)
            if self._weight_frac_cache_key is not None:
                # Exact rational delta between the prior and current weights;
                # every retained score moves by delta . feature vector.
                self._delta_from_key = self._weight_frac_cache_key
                self._delta_fracs = tuple(
                    cur - prev
                    for cur, prev in zip(new_fracs, self._weight_frac_cache)
                )
                self._delta_bias = new_bias - self._bias_frac_cache
            self._weight_frac_cache = new_fracs
            self._bias_frac_cache = new_bias
            self._weight_frac_cache_key = key
        return self._weight_frac_cache, self._bias_frac_cache

    def _exact_score_for_record(self, rec: _ScoredCandidateRecord) -> Fraction:
        key = self._weight_cache_key()
        if rec.cached_score_key == key and rec.cached_score is not None:
            return rec.cached_score
        weight_fracs, bias_frac = self._weight_fractions()
        if (
            rec.prev_score_key == self._delta_from_key
            and rec.prev_score is not None
            and self._delta_from_key is not None
        ):
            # Exact incremental update: one multiply-add per dimension instead
            # of rebuilding the full dot product from the new weights.
            score = rec.prev_score + self._delta_bias
            for delta_frac, vec_frac in zip(self._delta_fracs, rec.vector_fractions):
                score += delta_frac * vec_frac
        else:
            score = bias_frac
            for weight_frac, vec_frac in zip(weight_fracs, rec.vector_fractions):
                score += weight_frac * vec_frac
        rec.prev_score_key = rec.cached_score_key
        rec.prev_score = rec.cached_score
        rec.cached_score_key = key
        rec.cached_score = score
        return score

    def ingest_features(
        self,
        features: Iterable[NormalizedFoilFeature],
        batch_key: str,
        version_epoch: int | None = None,
    ) -> int:
        """Retain normalized features rationally and store by batch key."""
        if version_epoch is not None and int(version_epoch) != self._version_epoch:
            raise ValueError(
                f"stale version_epoch={version_epoch}, active={self._version_epoch}"
            )
        staged: list[_ScoredCandidateRecord] = []
        for feat in features:
            # The explicit version_epoch argument is the authoritative fence;
            # retained features may carry the epoch of an earlier forward
            # commit while remaining valid under the advanced lineage.
            vec = self._feature_vector(feat)
            staged.append(
                _ScoredCandidateRecord(
                    feature=feat,
                    feature_vector=vec,
                    vector_fractions=tuple(_to_fraction(v) for v in vec),
                    exact_cavitation=_to_fraction(feat.cavitation_risk),
                )
            )
        if not staged:
            return 0
        bucket = self._records_by_batch.setdefault(
            batch_key, (self._version_epoch, [])
        )[1]
        bucket.extend(staged)
        self._fold_records_into_aggregates(staged)
        return len(staged)

    def retract_batch(self, batch_key: str) -> int:
        """Remove all scored entries from a late-retracted batch with zero drift."""
        entry = self._records_by_batch.pop(batch_key, None)
        if entry is None:
            return 0
        # Exact rational removal: rebuild aggregates once from the retained
        # records. Revocation is a rare control-plane operation, whereas the
        # hot ingest/rank path remains incremental below.
        self._shard_aggregates = None
        return len(entry[1])

    def retained_candidate_keys(self) -> set[tuple[str, str, int, str]]:
        """Return the canonical sort keys of every retained wing record."""
        return {
            rec.feature.sort_key
            for (_epoch, recs) in self._records_by_batch.values()
            for rec in recs
        }

    def _active_canonical_records(self) -> list[_ScoredCandidateRecord]:
        dedup: dict[tuple[str, str, int, str], _ScoredCandidateRecord] = {}
        for batch_key in sorted(self._records_by_batch.keys()):
            _epoch, recs = self._records_by_batch[batch_key]
            for rec in recs:
                dedup[rec.feature.sort_key] = rec
        return [dedup[k] for k in sorted(dedup.keys())]

    @staticmethod
    def _empty_aggregate() -> dict[str, object]:
        return {
            "count": 0,
            "col_sums": [Fraction(0) for _ in range(5)],
            "sum_cav": Fraction(0),
            "max_cav": Fraction(0),
            "batch_keys": set(),
        }

    def _aggregate_sum_score(self, agg: dict[str, object]) -> Fraction:
        """Derive the exact shard score sum from column sums and active weights."""
        weight_fracs, bias_frac = self._weight_fractions()
        col_sums: list[Fraction] = agg["col_sums"]  # type: ignore[assignment]
        total = bias_frac * Fraction(int(agg["count"]))
        for weight_frac, col_sum in zip(weight_fracs, col_sums):
            total += weight_frac * col_sum
        return total

    def _fold_records_into_aggregates(self, records: Iterable[_ScoredCandidateRecord]) -> None:
        """Incrementally fold new records into the cached shard aggregates."""
        records = list(records)
        # A None cache after a rollback/retraction means retained historical
        # records are not yet aggregated. Rebuild from those records first, but
        # exclude the batch currently being ingested (it is folded below), so a
        # cold-start ingest with no history stays purely incremental.
        if self._shard_aggregates is None:
            current_keys = {id(rec) for rec in records}
            historical = [
                rec
                for rec in self._active_canonical_records()
                if id(rec) not in current_keys
            ]
            self._shard_aggregates = {}
            if historical:
                self._fold_records_into_aggregates(historical)
        aggregates = self._shard_aggregates
        assert aggregates is not None
        for rec in records:
            sid = rec.feature.shard_id
            agg = aggregates.setdefault(sid, self._empty_aggregate())
            col_sums: list[Fraction] = agg["col_sums"]  # type: ignore[assignment]
            for dim, vec_frac in enumerate(rec.vector_fractions):
                col_sums[dim] += vec_frac
            agg["sum_cav"] += rec.exact_cavitation
            if rec.exact_cavitation > agg["max_cav"]:
                agg["max_cav"] = rec.exact_cavitation
            agg["count"] += 1
            agg["batch_keys"].add(rec.feature.batch_key)

    def _ensure_shard_aggregates(self) -> dict[int, dict[str, object]]:
        """Build or return cached per-shard exact rational aggregates."""
        if self._shard_aggregates is not None:
            return self._shard_aggregates
        aggregates: dict[int, dict[str, object]] = {}
        self._shard_aggregates = aggregates
        for rec in self._active_canonical_records():
            sid = rec.feature.shard_id
            agg = aggregates.setdefault(sid, self._empty_aggregate())
            col_sums: list[Fraction] = agg["col_sums"]  # type: ignore[assignment]
            for dim, vec_frac in enumerate(rec.vector_fractions):
                col_sums[dim] += vec_frac
            agg["sum_cav"] += rec.exact_cavitation
            if rec.exact_cavitation > agg["max_cav"]:
                agg["max_cav"] = rec.exact_cavitation
            agg["count"] += 1
            agg["batch_keys"].add(rec.feature.batch_key)
        return aggregates

    def summarize_shards(self) -> tuple[ShardScoreSummary, ...]:
        """Produce exact per-shard rational reductions sorted by shard_id."""
        aggregates = self._ensure_shard_aggregates()
        summaries: list[ShardScoreSummary] = []
        for sid in sorted(aggregates.keys()):
            agg = aggregates[sid]
            count = int(agg["count"])
            sum_score: Fraction = self._aggregate_sum_score(agg)
            sum_cav: Fraction = agg["sum_cav"]  # type: ignore[assignment]
            max_cav: Fraction = agg["max_cav"]  # type: ignore[assignment]
            mean_score_frac = sum_score / Fraction(count)
            mean_cav_frac = sum_cav / Fraction(count)
            mean_score_str = quantize_fraction_12(mean_score_frac)
            summaries.append(
                ShardScoreSummary(
                    shard_id=sid,
                    candidate_count=count,
                    mean_score=float(mean_score_str),
                    mean_score_exact_str=mean_score_str,
                    mean_cavitation_risk=float(quantize_fraction_12(mean_cav_frac)),
                    max_cavitation_risk=float(quantize_fraction_12(max_cav)),
                    exact_sum_numerator=sum_score.numerator,
                    exact_sum_denominator=sum_score.denominator,
                    batch_keys=tuple(sorted(agg["batch_keys"])),  # type: ignore[arg-type]
                )
            )
        return tuple(summaries)

    @staticmethod
    def _tie_tuple(rec: _ScoredCandidateRecord) -> tuple[str, str, int, str]:
        feat = rec.feature
        return (feat.race_class, feat.foil_sku, feat.query_seq, feat.query_id)

    @staticmethod
    def _reversed_tie_key(
        tie: tuple[str, str, int, str]
    ) -> tuple["_ReversedText", "_ReversedText", int, "_ReversedText"]:
        # At equal score the board orders ties ascending, so the worst retained
        # entry (largest raw tie) must become the smallest heap key.
        return (
            _ReversedText(tie[0]),
            _ReversedText(tie[1]),
            -int(tie[2]),
            _ReversedText(tie[3]),
        )

    def _exact_effective_score(
        self, rec: _ScoredCandidateRecord, weight_fracs: dict[int, Fraction]
    ) -> Fraction:
        effective = self._exact_score_for_record(rec)
        sid = rec.feature.shard_id
        if sid in weight_fracs:
            effective = effective * weight_fracs[sid]
        return effective

    def _top_k_scored_pairs(
        self,
        query_id: str | None,
        top_k: int,
        quarantined: set[int],
        weight_fracs: dict[int, Fraction],
    ) -> tuple[list[tuple[Fraction, _ScoredCandidateRecord]], int]:
        """Return the exact Top-K (score, record) pairs via a proven min-heap.

        The heap key is (positive score, reversed tie), so its root is the
        worst entry under the board ordering (score desc, tie asc). A new
        entry replaces the root only when it ranks strictly better; the final
        retained set is re-sorted with the canonical board comparator.
        """
        heap: list[tuple[tuple[Fraction, tuple[object, ...]], tuple[str, str, int, str]]] = []
        rec_by_tie: dict[tuple[str, str, int, str], _ScoredCandidateRecord] = {}
        total = 0
        for rec in self._active_canonical_records():
            feat = rec.feature
            if (query_id is not None and feat.query_id != query_id) or feat.shard_id in quarantined:
                continue
            total += 1
            effective = self._exact_effective_score(rec, weight_fracs)
            tie = self._tie_tuple(rec)
            rec_by_tie[tie] = rec
            heap_key = (effective, self._reversed_tie_key(tie))
            if len(heap) < top_k:
                heapq.heappush(heap, (heap_key, tie))
            elif heap_key > heap[0][0]:
                heapq.heapreplace(heap, (heap_key, tie))

        pairs = [
            (self._exact_effective_score(rec_by_tie[tie], weight_fracs), rec_by_tie[tie])
            for _key, tie in heap
        ]
        pairs.sort(
            key=lambda item: (
                -item[0],
                item[1].feature.race_class,
                item[1].feature.foil_sku,
                item[1].feature.query_seq,
                item[1].feature.query_id,
            )
        )
        return pairs, total

    def rank_top_k(
        self,
        query_id: str | None = None,
        top_k: int = 5,
        shard_weights: dict[int, float] | None = None,
        quarantined_shards: Iterable[int] = (),
    ) -> TopKRankingResult:
        """Compute deterministic Top-K ranking with exact rational tie-breaking."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        quarantined = set(quarantined_shards)
        weight_fracs: dict[int, Fraction] = (
            {sid: _to_fraction(w) for sid, w in shard_weights.items()}
            if shard_weights is not None
            else {}
        )

        scored_pairs, total_candidates = self._top_k_scored_pairs(
            query_id, top_k, quarantined, weight_fracs
        )
        entries: list[RankedFoilEntry] = []
        for idx, (eff_score, rec) in enumerate(scored_pairs, start=1):
            score_str = quantize_fraction_12(eff_score)
            entries.append(
                RankedFoilEntry(
                    rank=idx,
                    query_id=rec.feature.query_id,
                    race_class=rec.feature.race_class,
                    foil_sku=rec.feature.foil_sku,
                    query_seq=rec.feature.query_seq,
                    shard_id=rec.feature.shard_id,
                    batch_key=rec.feature.batch_key,
                    score=float(score_str),
                    score_exact_str=score_str,
                    label_relevance=rec.feature.label_relevance,
                    feature_vector=rec.feature_vector,
                )
            )

        digest_builder = hashlib.sha256()
        for entry in entries:
            line = (
                f"{entry.rank}|{entry.race_class}|{entry.foil_sku}|"
                f"{entry.query_seq}|{entry.query_id}|{entry.score_exact_str}\n"
            )
            digest_builder.update(line.encode("utf-8"))

        return TopKRankingResult(
            query_id=query_id or "*",
            top_k=tuple(entries),
            total_candidates=total_candidates,
            shard_summaries=self.summarize_shards(),
            version_epoch=self._version_epoch,
            ranking_digest=digest_builder.hexdigest(),
        )


    def rank_batch_entries(
        self,
        batch_key: str,
        shard_weights: dict[int, float] | None = None,
        quarantined_shards: Iterable[int] = (),
        limit: int | None = None,
    ) -> list[RankedFoilEntry]:
        """Rank the wings of one batch for the AoA gradient.

        Scoping the pairwise update to the batch's own ranked wings makes the
        gradient a deterministic function of that batch alone, so a rollback
        replay reproduces the identical weight update even when none of the
        batch's wings enter the cumulative global Top-K. ``limit`` caps the
        entries to the configured Top-K, keeping pairwise cost O(K^2) rather
        than quadratic in the full (potentially large) batch.
        """
        quarantined = set(quarantined_shards)
        weight_fracs: dict[int, Fraction] = (
            {sid: _to_fraction(w) for sid, w in shard_weights.items()}
            if shard_weights is not None
            else {}
        )
        batch_records = [
            rec
            for rec in self._active_canonical_records()
            if rec.feature.batch_key == batch_key and rec.feature.shard_id not in quarantined
        ]
        scored = [
            (self._exact_effective_score(rec, weight_fracs), rec) for rec in batch_records
        ]
        scored.sort(
            key=lambda item: (
                -item[0],
                item[1].feature.race_class,
                item[1].feature.foil_sku,
                item[1].feature.query_seq,
                item[1].feature.query_id,
            )
        )
        if limit is not None and limit > 0:
            scored = scored[:limit]
        entries: list[RankedFoilEntry] = []
        for idx, (eff_score, rec) in enumerate(scored, start=1):
            score_str = quantize_fraction_12(eff_score)
            entries.append(
                RankedFoilEntry(
                    rank=idx,
                    query_id=rec.feature.query_id,
                    race_class=rec.feature.race_class,
                    foil_sku=rec.feature.foil_sku,
                    query_seq=rec.feature.query_seq,
                    shard_id=rec.feature.shard_id,
                    batch_key=rec.feature.batch_key,
                    score=float(score_str),
                    score_exact_str=score_str,
                    label_relevance=rec.feature.label_relevance,
                    feature_vector=rec.feature_vector,
                )
            )
        return entries

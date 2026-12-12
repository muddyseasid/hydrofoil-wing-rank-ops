"""End-to-end orchestration pipeline for hydrofoil carbon-wing ranking."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Any, Iterable

from hydrofoil_wing_rank.aoa_rank_accum import AoAAccumConfig, AoARankAccumulator
from hydrofoil_wing_rank.cavitation_gate import CavitationGateConfig, CavitationGateService
from hydrofoil_wing_rank.foil_cand_intake import (
    FoilCandidateIntakeService,
    IntakeConfig,
    RawFoilCandidate,
)
from hydrofoil_wing_rank.foil_version_db import FoilVersionLedger, RollbackOutcome
from hydrofoil_wing_rank.lift_drag_norm import LiftDragNormalizer
from hydrofoil_wing_rank.wing_shard_scorer import ScoringWeights, WingShardScorer


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json if present."""
    if config_path is not None:
        target = Path(config_path)
    else:
        target = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if target.is_file():
        return dict(json.loads(target.read_text(encoding="utf-8")))
    return {
        "intake": {},
        "scoring": {"top_k": 5},
        "aoa_accum": {},
        "cavitation_gate": {},
    }


def _canonical_payload_hash(
    batch_key: str, candidates: Iterable[RawFoilCandidate]
) -> str:
    items = sorted(
        candidates,
        key=lambda c: (c.race_class, c.foil_sku, int(c.query_seq), c.query_id),
    )
    digest = hashlib.sha256()
    digest.update(f"batch={batch_key}\n".encode("utf-8"))
    for c in items:
        row = (
            f"{c.query_id}|{c.race_class}|{c.foil_sku}|{c.query_seq}|{c.catalog_ts}|"
            f"{c.front_wing_area_cm2:.6f}|{c.aspect_ratio:.6f}|{c.stabilizer_shim_deg:.6f}|"
            f"{c.wind_knots:.6f}|{c.rider_weight_kg:.6f}|{c.lift_drag_ratio:.6f}|"
            f"{c.chord_camber_pct:.6f}|{c.takeoff_knots:.6f}|"
            f"{c.cavitation_risk:.6f}|{c.in_stock}|{c.is_padding}|{c.label_relevance:.6f}\n"
        )
        digest.update(row.encode("utf-8"))
    return digest.hexdigest()


@dataclass(frozen=True)
class BatchRankResponse:
    """Structured response for a submitted micro-batch ranking operation."""

    status: str
    batch_key: str
    version_epoch: int
    accepted_count: int
    dropped_counts: dict[str, int]
    top_k: tuple[dict[str, Any], ...]
    ranking_digest: str
    updated_weights: tuple[float, float, float, float, float]
    gate_decision: dict[str, Any]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "batch_key": self.batch_key,
            "version_epoch": self.version_epoch,
            "accepted_count": self.accepted_count,
            "dropped_counts": self.dropped_counts,
            "top_k": list(self.top_k),
            "ranking_digest": self.ranking_digest,
            "updated_weights": list(self.updated_weights),
            "gate_decision": self.gate_decision,
            "message": self.message,
        }


class HydrofoilRankPipeline:
    """Coordinated ranking pipeline spanning intake, scoring, gating, and WAL ledger."""

    def __init__(
        self,
        db_path: str = ":memory:",
        config: dict[str, Any] | None = None,
    ) -> None:
        cfg = config if config is not None else load_default_config()
        intake_raw = cfg.get("intake", {})
        scoring_raw = cfg.get("scoring", {})
        aoa_raw = cfg.get("aoa_accum", {})
        gate_raw = cfg.get("cavitation_gate", {})

        self._top_k_default = int(scoring_raw.get("top_k", 5))
        self._bias = float(scoring_raw.get("bias", 0.05))
        initial_weights = (
            float(scoring_raw.get("w_lift_drag", 0.42)),
            float(scoring_raw.get("w_chord_camber", 0.18)),
            float(scoring_raw.get("w_takeoff_speed", 0.22)),
            float(scoring_raw.get("w_shim_angle", 0.12)),
            float(scoring_raw.get("w_cavitation_penalty", 0.35)),
        )

        # Serializes every mutating request so a batch is always processed
        # end-to-end under exactly one active policy version (no mixed boards).
        self._lock = threading.RLock()
        self._ledger = FoilVersionLedger(db_path=db_path, initial_weights=initial_weights)
        active_epoch = self._ledger.active_epoch()
        active_ver = self._ledger.get_version(active_epoch)
        cur_weights = active_ver.weights if active_ver is not None else initial_weights

        self._intake = FoilCandidateIntakeService(IntakeConfig(**intake_raw))
        self._normalizer = LiftDragNormalizer(version_epoch=active_epoch)
        self._scorer = WingShardScorer(
            ScoringWeights.from_tuple(cur_weights, bias=self._bias, version_epoch=active_epoch)
        )
        self._accum = AoARankAccumulator(
            initial_weights=cur_weights,
            config=AoAAccumConfig(**aoa_raw),
            version_epoch=active_epoch,
        )
        self._gate = CavitationGateService(
            config=CavitationGateConfig(**gate_raw),
            version_epoch=active_epoch,
        )
        # Checkpointed gate drift baselines per committed epoch so a rollback
        # restores the exact baseline the historical leaderboard was gated on.
        self._gate_baseline_snapshots: dict[int, tuple[tuple[int, Any], ...]] = {
            active_epoch: self._gate.snapshot_baseline()
        }

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    @property
    def active_epoch(self) -> int:
        return self._ledger.active_epoch()

    def ingest_and_rank_batch(
        self,
        batch_key: str,
        raw_candidates: Iterable[RawFoilCandidate],
        expected_epoch: int | None = None,
        top_k: int | None = None,
        cutoff_ts: int | None = None,
    ) -> BatchRankResponse:
        """Execute intake, normalization, scoring, gating, AoA update, and WAL commit."""
        with self._lock:
            raw_list = list(raw_candidates)
            payload_hash = _canonical_payload_hash(batch_key, raw_list)
            target_epoch = (
                self._ledger.active_epoch() if expected_epoch is None else int(expected_epoch)
            )
            k_val = self._top_k_default if top_k is None else int(top_k)

            report = self._intake.ingest(
                raw_list,
                cutoff_ts=cutoff_ts,
                batch_key_override=batch_key,
            )
            dropped = {
                "causal": report.dropped_causal,
                "masked": report.dropped_masked,
                "non_finite": report.dropped_non_finite,
                "bounds": report.dropped_bounds,
                "duplicate": report.dropped_duplicate,
            }

            cur_epoch = self._ledger.active_epoch()
            if target_epoch != cur_epoch:
                existing_outcome = self._ledger.commit_rank_batch(
                    batch_key=batch_key,
                    payload_hash=payload_hash,
                    expected_epoch=target_epoch,
                    next_weights=self._accum.current_weights,
                    ranking_digest="stale",
                    candidate_count=len(report.accepted),
                )
                # Stale submissions never touch staged modules: the active
                # epoch fence would reject them and cumulative state must
                # remain byte-identical for reproducible reruns.
                return BatchRankResponse(
                    status=existing_outcome.status,
                    batch_key=batch_key,
                    version_epoch=existing_outcome.version_epoch,
                    accepted_count=len(report.accepted),
                    dropped_counts=dropped,
                    top_k=(),
                    ranking_digest="",
                    updated_weights=self._accum.current_weights,
                    gate_decision={},
                    message=existing_outcome.message,
                )

            # Stage into the cumulative windows; canonical ordering inside the
            # normalizer makes results independent of arrival order.
            self._normalizer.stage_candidates(
                report.accepted, batch_key=batch_key, version_epoch=cur_epoch
            )
            # Streaming normalization is O(batch size) with exact rational
            # online moments; published wing features stay frozen once emitted.
            norm_out = self._normalizer.streaming_normalize_batch(
                report.accepted, batch_key=batch_key, version_epoch=cur_epoch
            )
            # The scorer keeps one weight-independent record per wing key, so
            # only newly published features are ingested; retained wings keep
            # their frozen feature vector across rollback replays.
            retained_keys = self._scorer.retained_candidate_keys()
            fresh_features = [
                feat
                for feat in norm_out
                if feat.sort_key not in retained_keys
            ]
            self._scorer.ingest_features(
                fresh_features, batch_key=batch_key, version_epoch=cur_epoch
            )
            # A single gate evaluation both decides this batch and, only after
            # a successful ledger commit below, folds the healthy baseline in.
            pre_eval_baseline = self._gate.snapshot_baseline()
            gate_dec = self._gate.evaluate_shards(
                self._scorer.summarize_shards(),
                version_epoch=cur_epoch,
                commit_baseline=False,
            )
            top_ranking = self._scorer.rank_top_k(
                top_k=k_val,
                shard_weights=gate_dec.shard_weights,
                quarantined_shards=gate_dec.quarantined_shards,
            )
            # The AoA pairwise update is scoped deterministically to this
            # batch's own ranked wings, so rollback replays reproduce the exact
            # weight update regardless of the cumulative global Top-K.
            batch_entries = self._scorer.rank_batch_entries(
                batch_key=batch_key,
                shard_weights=gate_dec.shard_weights,
                quarantined_shards=gate_dec.quarantined_shards,
                limit=k_val,
            )
            if not batch_entries:
                batch_entries = list(top_ranking.top_k)

            # Compute candidate weight update on a fresh staging view before ledger commit.
            self._accum.stage_entries(
                batch_entries, batch_key=batch_key, version_epoch=cur_epoch
            )
            preview = self._accum.summarize_staged()
            pre_weights = self._accum.current_weights
            pre_step = self._accum.step_index
            update = self._accum.apply_staged_update(next_version_epoch=cur_epoch + 1)

            outcome = self._ledger.commit_rank_batch(
                batch_key=batch_key,
                payload_hash=payload_hash,
                expected_epoch=target_epoch,
                next_weights=update.weights,
                ranking_digest=top_ranking.ranking_digest,
                candidate_count=len(report.accepted),
            )

            if outcome.status != "committed":
                # Ledger rejected the batch (idempotent replay or conflict):
                # roll back the in-memory gradient step so weights, step
                # index, and staged buffers reproduce the committed lineage.
                self._accum.rollback_to_version(cur_epoch, pre_weights, pre_step)
                if outcome.status == "idempotent_replay":
                    original_digest = (
                        self._ledger.committed_ranking_digest(batch_key) or ""
                    )
                    return BatchRankResponse(
                        status=outcome.status,
                        batch_key=batch_key,
                        version_epoch=outcome.version_epoch,
                        accepted_count=len(report.accepted),
                        dropped_counts=dropped,
                        top_k=tuple(),
                        ranking_digest=original_digest,
                        updated_weights=self._accum.current_weights,
                        gate_decision={**gate_dec.to_dict(), "staged_pairs": preview.staged_pairs},
                        message=outcome.message,
                    )
                return BatchRankResponse(
                    status=outcome.status,
                    batch_key=batch_key,
                    version_epoch=outcome.version_epoch,
                    accepted_count=len(report.accepted),
                    dropped_counts=dropped,
                    top_k=tuple(),
                    ranking_digest="",
                    updated_weights=self._accum.current_weights,
                    gate_decision={},
                    message=outcome.message,
                )

            # Commit healthy gate baseline and advance all downstream module
            # fences WITHOUT wiping cumulative intake/score state, so the next
            # micro-batch ranks every wing seen so far under one policy epoch.
            self._gate.evaluate_shards(
                self._scorer.summarize_shards(),
                version_epoch=cur_epoch,
                commit_baseline=True,
            )
            # Index the PRE-evaluation baseline by the committed version epoch.
            # Rolling back to checkpoint outcome.version_epoch restores exactly
            # the baseline that existed before the batch producing it, so the
            # next replay evaluates against the identical drift reference.
            self._gate_baseline_snapshots[outcome.version_epoch] = pre_eval_baseline
            self._gate.advance_version(outcome.version_epoch)
            self._normalizer.advance_version(outcome.version_epoch)
            self._scorer.advance_version(
                outcome.version_epoch,
                ScoringWeights.from_tuple(
                    update.weights,
                    bias=self._bias,
                    version_epoch=outcome.version_epoch,
                ),
            )

            return BatchRankResponse(
                status="committed",
                batch_key=batch_key,
                version_epoch=outcome.version_epoch,
                accepted_count=len(report.accepted),
                dropped_counts=dropped,
                top_k=tuple(e.to_dict() for e in top_ranking.top_k),
                ranking_digest=top_ranking.ranking_digest,
                updated_weights=update.weights,
                gate_decision={**gate_dec.to_dict(), "staged_pairs": preview.staged_pairs},
                message=outcome.message,
            )

    def revoke_batch(self, batch_key: str, reason: str = "late_retraction") -> bool:
        """Revoke a previously committed batch in ledger and clear staged buffers."""
        with self._lock:
            removed_norm = self._normalizer.retract_batch(batch_key)
            removed_scorer = self._scorer.retract_batch(batch_key)
            self._accum.retract_batch(batch_key)
            revoked = self._ledger.revoke_batch(batch_key=batch_key, reason=reason)
            return revoked and (removed_norm >= 0 and removed_scorer >= 0)

    def rollback_to_epoch(self, target_epoch: int) -> RollbackOutcome:
        """Atomically roll back WAL ledger and fence/reset all downstream modules."""
        with self._lock:
            outcome = self._ledger.rollback_to_epoch(target_epoch=target_epoch)
            new_epoch = outcome.new_active_epoch
            restored_weights = outcome.restored_weights

            # Rollback restores checkpointed policy state (weights, gradient
            # step, gate baseline, fences) while retaining confirmed wing
            # observations up to the target epoch, so replaying the same
            # sea state reproduces the historical scores and ranks exactly.
            self._normalizer.reset_for_version(new_epoch, retained_epoch=target_epoch)
            self._scorer.reset_for_version(
                new_epoch,
                ScoringWeights.from_tuple(
                    restored_weights,
                    bias=self._bias,
                    version_epoch=new_epoch,
                ),
                retained_epoch=target_epoch,
            )
            self._accum.rollback_to_version(
                new_version_epoch=new_epoch,
                restored_weights=restored_weights,
                restored_step_index=target_epoch,
            )
            # Snapshot key v holds the baseline immediately before the batch
            # that committed version v. Replaying descendant batches after a
            # rollback to target needs the baseline that existed right before
            # the first revoked batch, i.e. the smallest committed key > target
            # (falling back to the target's own baseline for a full reset).
            later_keys = sorted(k for k in self._gate_baseline_snapshots if k > target_epoch)
            snapshot_key = later_keys[0] if later_keys else target_epoch
            checkpoint_snapshot = self._gate_baseline_snapshots.get(snapshot_key, ())
            self._gate.restore_baseline(checkpoint_snapshot, version_epoch=new_epoch)
            return outcome

    def ledger_snapshot(self) -> dict[str, Any]:
        """Return persisted SQLite WAL ledger state and active module epochs."""
        with self._lock:
            snap = self._ledger.ledger_snapshot()
            snap["module_epochs"] = {
                "normalizer": self._normalizer.version_epoch,
                "scorer": self._scorer.version_epoch,
                "accumulator": self._accum.version_epoch,
                "cavitation_gate": self._gate.version_epoch,
            }
            return snap

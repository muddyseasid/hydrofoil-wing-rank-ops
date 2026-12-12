"""End-to-end pipeline guarantees: cumulative boards, rollback reproduction, fencing.

These tests encode the operational invariants required for safe AoA scoring
rollouts: one policy version per batch, exact reproduction of the historical
leaderboard after rollback + replay, and order/bounds invariance for normal
wings when the sea state arrives shuffled or contains out-of-range rows.
"""

from __future__ import annotations

from dataclasses import replace
import random
import unittest

from hydrofoil_wing_rank.pipeline import HydrofoilRankPipeline
from hydrofoil_wing_rank.wing_parity_probe import build_synthetic_regatta_candidates


class TestPipelineCumulativeRanking(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = HydrofoilRankPipeline(db_path=":memory:")
        # Distinct query_id per batch keeps canonical sort keys disjoint; the
        # synthetic generator derives SKU/seq from index regardless of seed.
        self.b1 = build_synthetic_regatta_candidates(12, seed=101, query_id="sea-1", batch_key="batch-a")
        self.b2 = build_synthetic_regatta_candidates(12, seed=202, query_id="sea-2", batch_key="batch-b")
        self.b3 = build_synthetic_regatta_candidates(12, seed=303, query_id="sea-3", batch_key="batch-c")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_batches_accumulate_into_one_cumulative_board(self) -> None:
        r1 = self.pipeline.ingest_and_rank_batch("batch-a", self.b1, expected_epoch=0, top_k=8)
        r2 = self.pipeline.ingest_and_rank_batch("batch-b", self.b2, expected_epoch=1, top_k=8)
        r3 = self.pipeline.ingest_and_rank_batch("batch-c", self.b3, expected_epoch=2, top_k=8)

        self.assertEqual([r1.version_epoch, r2.version_epoch, r3.version_epoch], [1, 2, 3])
        # Historical batches remain part of the scorer/normalizer windows.
        self.assertEqual(
            sorted(self.pipeline._scorer._records_by_batch.keys()),
            ["batch-a", "batch-b", "batch-c"],
        )
        board_skus = {e["foil_sku"] for e in r3.top_k}
        self.assertTrue(board_skus & {c.foil_sku for c in self.b1})
        self.assertTrue(board_skus & {c.foil_sku for c in self.b3})
        epochs = self.pipeline.ledger_snapshot()["module_epochs"]
        self.assertEqual(epochs, {"normalizer": 3, "scorer": 3, "accumulator": 3, "cavitation_gate": 3})

    def test_stale_epoch_submission_is_fenced_without_state_mutation(self) -> None:
        self.pipeline.ingest_and_rank_batch("batch-a", self.b1, expected_epoch=0, top_k=8)
        stale = self.pipeline.ingest_and_rank_batch("late", self.b2, expected_epoch=0, top_k=8)
        self.assertEqual(stale.status, "stale_version")
        self.assertEqual(stale.top_k, ())
        good = self.pipeline.ingest_and_rank_batch("batch-b", self.b2, expected_epoch=1, top_k=8)
        self.assertEqual(good.status, "committed")
        self.assertEqual(good.version_epoch, 2)

    def test_idempotent_replay_returns_original_digest_without_double_update(self) -> None:
        first = self.pipeline.ingest_and_rank_batch("dup", self.b1, expected_epoch=0, top_k=8)
        weights_after_first = first.updated_weights
        replay = self.pipeline.ingest_and_rank_batch("dup", self.b1, expected_epoch=1, top_k=8)
        self.assertEqual(replay.status, "idempotent_replay")
        self.assertEqual(replay.ranking_digest, first.ranking_digest)
        self.assertEqual(replay.updated_weights, weights_after_first)
        self.assertEqual(self.pipeline.active_epoch, 1)


class TestPipelineRollbackReproduction(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = HydrofoilRankPipeline(db_path=":memory:")
        self.b1 = build_synthetic_regatta_candidates(12, seed=101, query_id="sea-1", batch_key="batch-a")
        self.b2 = build_synthetic_regatta_candidates(12, seed=202, query_id="sea-2", batch_key="batch-b")
        self.b3 = build_synthetic_regatta_candidates(12, seed=303, query_id="sea-3", batch_key="batch-c")
        self.r1 = self.pipeline.ingest_and_rank_batch("batch-a", self.b1, expected_epoch=0, top_k=8)
        self.r2 = self.pipeline.ingest_and_rank_batch("batch-b", self.b2, expected_epoch=1, top_k=8)
        self.r3 = self.pipeline.ingest_and_rank_batch("batch-c", self.b3, expected_epoch=2, top_k=8)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_mid_chain_rollback_replay_reproduces_scores_ranks_and_weights(self) -> None:
        rb = self.pipeline.rollback_to_epoch(2)
        self.assertEqual(rb.restored_weights, self.r2.updated_weights)
        rerun = self.pipeline.ingest_and_rank_batch(
            "batch-c-rr", self.b3, expected_epoch=rb.new_active_epoch, top_k=8
        )
        self.assertEqual(rerun.ranking_digest, self.r3.ranking_digest)
        self.assertEqual(rerun.updated_weights, self.r3.updated_weights)
        self.assertEqual(
            [(e["foil_sku"], e["score_exact_str"]) for e in rerun.top_k],
            [(e["foil_sku"], e["score_exact_str"]) for e in self.r3.top_k],
        )

    def test_genesis_rollback_full_replay_reproduces_entire_lineage(self) -> None:
        self.pipeline.rollback_to_epoch(0)
        epoch = self.pipeline.active_epoch
        x1 = self.pipeline.ingest_and_rank_batch("a-rr", self.b1, expected_epoch=epoch, top_k=8)
        x2 = self.pipeline.ingest_and_rank_batch("b-rr", self.b2, expected_epoch=self.pipeline.active_epoch, top_k=8)
        x3 = self.pipeline.ingest_and_rank_batch("c-rr", self.b3, expected_epoch=self.pipeline.active_epoch, top_k=8)
        for rerun, original in ((x1, self.r1), (x2, self.r2), (x3, self.r3)):
            self.assertEqual(rerun.ranking_digest, original.ranking_digest)
            self.assertEqual(rerun.updated_weights, original.updated_weights)

    def test_rollback_is_deterministic_across_repeated_cycles(self) -> None:
        self.pipeline.rollback_to_epoch(0)
        first = self.pipeline.ingest_and_rank_batch(
            "a-1", self.b1, expected_epoch=self.pipeline.active_epoch, top_k=8
        )
        self.pipeline.rollback_to_epoch(0)
        second = self.pipeline.ingest_and_rank_batch(
            "a-2", self.b1, expected_epoch=self.pipeline.active_epoch, top_k=8
        )
        self.assertEqual(first.ranking_digest, second.ranking_digest)
        self.assertEqual(first.updated_weights, second.updated_weights)


class TestPipelineOrderAndBoundsInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.base = build_synthetic_regatta_candidates(20, seed=777)

    def _run(self, batch_key: str, candidates: list) :
        pipeline = HydrofoilRankPipeline(db_path=":memory:")
        try:
            return pipeline.ingest_and_rank_batch(batch_key, candidates, expected_epoch=0, top_k=10)
        finally:
            pipeline.close()

    def test_shuffled_arrival_matches_ordered_board(self) -> None:
        shuffled = list(self.base)
        random.Random(2026).shuffle(shuffled)
        ordered = self._run("ordered", list(self.base))
        result = self._run("shuffled", shuffled)
        self.assertEqual(result.ranking_digest, ordered.ranking_digest)
        self.assertEqual(result.updated_weights, ordered.updated_weights)

    def test_out_of_bounds_wind_rows_do_not_change_normal_wing_board(self) -> None:
        ordered = self._run("ordered", list(self.base))
        for label, wind in (("high", 99.0), ("low", 2.0)):
            polluted = list(self.base) + [
                replace(self.base[0], foil_sku=f"OOB-{label}", query_seq=4000, wind_knots=wind)
            ]
            result = self._run(f"oob-{label}", polluted)
            self.assertEqual(result.dropped_counts["bounds"], 1)
            self.assertEqual(result.ranking_digest, ordered.ranking_digest)
            self.assertEqual(result.updated_weights, ordered.updated_weights)

    def test_non_finite_rows_are_masked_without_board_change(self) -> None:
        ordered = self._run("ordered", list(self.base))
        polluted = list(self.base) + [
            replace(self.base[0], foil_sku="OOB-NAN", query_seq=4001, wind_knots=float("nan"))
        ]
        result = self._run("oob-nan", polluted)
        self.assertEqual(result.dropped_counts["non_finite"], 1)
        self.assertEqual(result.ranking_digest, ordered.ranking_digest)


if __name__ == "__main__":
    unittest.main()

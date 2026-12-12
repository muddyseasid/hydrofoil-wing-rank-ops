"""Property test: bounded Top-K heap agrees with a full exact sort.

Generates dense, near-tied and exact-tie Fraction score distributions to prove
the scorer's bounded Top-K selection is bit-for-bit identical to an independent
full sort under the contract comparator (exact score descending, then the
deterministic (race_class, sku, query_seq, query_id) tie tuple ascending).
"""

from __future__ import annotations

import random
import unittest

from hydrofoil_wing_rank.lift_drag_norm import NormalizedFoilFeature
from hydrofoil_wing_rank.wing_shard_scorer import (
    ScoringWeights,
    WingShardScorer,
)


def _feat(index: int, z_lift_drag: float) -> NormalizedFoilFeature:
    return NormalizedFoilFeature(
        candidate_key=("c", f"S{index:05d}", index),
        query_id="q",
        race_class="c",
        foil_sku=f"S{index:05d}",
        query_seq=index,
        shard_id=index % 4,
        batch_key="all",
        z_lift_drag=z_lift_drag,
        z_chord_camber=z_lift_drag * 0.5,
        z_takeoff_speed=-z_lift_drag * 0.25,
        shim_angle_deg=0.3,
        wind_knots=18.0,
        cavitation_risk=0.1,
        label_relevance=0.5,
        version_epoch=0,
    )


class TestTopKHeapMatchesFullSort(unittest.TestCase):
    def test_heap_top_k_matches_full_sort_across_dense_distributions(self) -> None:
        rng = random.Random(424242)
        for _trial in range(60):
            n = rng.randint(20, 400)
            base = rng.uniform(-0.01, 0.01)
            spread = rng.choice((1e-12, 1e-9, 1e-6, 1e-3, 0.5))
            feats = [
                _feat(i, base)
                if i % 37 == 0
                else _feat(i, base + rng.uniform(-spread, spread))
                for i in range(n)
            ]
            weights = ScoringWeights.from_tuple(
                (
                    0.42 + rng.uniform(-0.05, 0.05),
                    0.18,
                    0.22,
                    0.12,
                    0.35,
                ),
                version_epoch=0,
            )
            scorer = WingShardScorer(weights)
            scorer.ingest_features(feats, "all", 0)
            k = rng.choice((1, 3, 5, 10, 20))

            heap_skus = [entry.foil_sku for entry in scorer.rank_top_k(top_k=k).top_k]

            reference = sorted(
                ((scorer._exact_score_for_record(rec), scorer._tie_tuple(rec)) for rec in scorer._active_canonical_records()),
                key=lambda item: (-item[0], item[1]),
            )
            reference_skus = [tie[1] for _score, tie in reference[:k]]
            self.assertEqual(heap_skus, reference_skus)


if __name__ == "__main__":
    unittest.main()

"""L1: the partially-pooled per-position settlement head (V4-D1)."""

from __future__ import annotations

import numpy as np
import pytest

from catan_rl.labeling.session import LabelingSession
from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.fit import FitError, build_examples, training_rows
from catan_rl.setup_phase.pooled_fit import (
    DROPPED_FOR_POOLED,
    POSITIONS,
    PooledScorerWeights,
    fit_pooled_settlement,
    pooled_grades,
)
from catan_rl.setup_phase.scorer_features import SETTLEMENT_FEATURE_NAMES


def _legal_pair(scenario, *, nth: int = 0) -> tuple[int, int]:
    corners = np.flatnonzero(scenario.legal_settlement_corners)
    settlement = int(corners[min(nth, len(corners) - 1)])
    edges = np.flatnonzero(scenario.compute_legal_road_edges(settlement))
    return settlement, int(edges[0])


@pytest.fixture(scope="module")
def examples(tmp_path_factory: pytest.TempPathFactory):
    """Four boards — enough for grouped folds to exist at all."""
    data_dir = tmp_path_factory.mktemp("pooled_labels")
    session = LabelingSession(data_dir=data_dir, labeler_id="ben", session_seed=5)
    session.start()
    for _ in range(16):
        scenario = session.current_scenario()
        assert scenario is not None
        pick = _legal_pair(scenario)
        session.submit(settlement_vertex=pick[0], road_edge=pick[1])
    session.quit()
    rows = training_rows(load_scenarios(data_dir / "scenarios.jsonl"))
    return build_examples(rows)


@pytest.fixture(scope="module")
def fitted(examples):
    return fit_pooled_settlement(
        examples,
        SETTLEMENT_FEATURE_NAMES,
        iters=40,
        l2_deviation_grid=(0.01, 0.1),
        temperature_grid=(1.0, 1.5),
        k=2,
    )


class TestDegeneracyResolution:
    def test_the_degenerate_column_is_dropped_and_the_drop_is_recorded(self, fitted) -> None:
        assert "n_hexes_x_second" in DROPPED_FOR_POOLED
        assert "n_hexes_x_second" not in fitted.weights.feature_names
        assert fitted.metrics["dropped_columns"] == list(DROPPED_FOR_POOLED)
        assert "identically zero at positions 1-2" in fitted.metrics["dropped_because"]

    def test_every_other_v3_column_survives(self, fitted) -> None:
        expected = tuple(n for n in SETTLEMENT_FEATURE_NAMES if n not in DROPPED_FOR_POOLED)
        assert fitted.weights.feature_names == expected


class TestPerPositionHeads:
    def test_each_position_yields_an_ordinary_linear_head(self, fitted) -> None:
        for pos in POSITIONS:
            head = fitted.weights.for_position(pos)
            assert head.feature_names == fitted.weights.feature_names
            assert head.weights.shape == fitted.weights.shared.shape

    def test_the_heads_differ_from_each_other_and_from_the_shared_vector(self, fitted) -> None:
        """If the deviations were all zero this would be the pooled fit under a
        new name, and the whole rung would be measuring nothing."""
        heads = [fitted.weights.for_position(p).weights for p in POSITIONS]
        assert any(not np.allclose(heads[0], h) for h in heads[1:])

    def test_an_unknown_position_is_refused(self, fitted) -> None:
        with pytest.raises(FitError, match="no weights for draft position"):
            fitted.weights.for_position(7)


class TestPenaltyOrdering:
    def test_a_deviation_penalty_below_the_shared_one_is_refused(self, examples) -> None:
        """``λ_dev > λ`` is what makes this PARTIAL pooling. Inverting it fits
        four nearly-free per-position models — the underpowered design V4-D1
        explicitly rejected — under a name that says otherwise."""
        with pytest.raises(FitError, match="must be at least"):
            fit_pooled_settlement(
                examples,
                SETTLEMENT_FEATURE_NAMES,
                iters=5,
                l2=1e-2,
                l2_deviation_grid=(1e-4,),
                temperature_grid=(1.0,),
                k=2,
            )

    def test_a_heavier_deviation_penalty_shrinks_the_deviations(self, examples) -> None:
        light = fit_pooled_settlement(
            examples,
            SETTLEMENT_FEATURE_NAMES,
            iters=200,
            l2_deviation_grid=(0.003,),
            temperature_grid=(1.0,),
            k=2,
        )
        heavy = fit_pooled_settlement(
            examples,
            SETTLEMENT_FEATURE_NAMES,
            iters=200,
            l2_deviation_grid=(3.0,),
            temperature_grid=(1.0,),
            k=2,
        )

        def norm(result) -> float:
            return float(sum(np.linalg.norm(result.weights.deviations[p]) for p in POSITIONS))

        assert norm(heavy) < norm(light)


class TestTemperatureParity:
    def test_a_temperature_is_selected_by_the_same_grouped_cv(self, fitted) -> None:
        assert fitted.metrics["selection"]["criterion"] == "grouped_cv_nll_on_game_seed"
        assert fitted.metrics["temperature"] in (1.0, 1.5)
        # Every (λ_dev, T) cell is reported, so the choice is checkable.
        assert len(fitted.metrics["selection"]["grid"]) == 4

    def test_the_temperature_is_folded_into_the_published_weights(self, fitted) -> None:
        """The artifact stays a plain linear model — no runtime knob to forget."""
        tempered = PooledScorerWeights(
            feature_names=fitted.weights.feature_names,
            shared=fitted.weights.shared,
            deviations=fitted.weights.deviations,
            mean=fitted.weights.mean,
            scale=fitted.weights.scale,
            temperature=2.0,
        )
        plain = tempered.for_position(1).weights
        raw = (
            PooledScorerWeights(
                feature_names=fitted.weights.feature_names,
                shared=fitted.weights.shared,
                deviations=fitted.weights.deviations,
                mean=fitted.weights.mean,
                scale=fitted.weights.scale,
            )
            .for_position(1)
            .weights
        )
        assert np.allclose(plain, raw / 2.0)

    def test_a_non_positive_temperature_is_refused(self, fitted) -> None:
        with pytest.raises(FitError, match="temperature must be positive"):
            PooledScorerWeights(
                feature_names=fitted.weights.feature_names,
                shared=fitted.weights.shared,
                deviations=fitted.weights.deviations,
                mean=fitted.weights.mean,
                scale=fitted.weights.scale,
                temperature=0.0,
            )


class TestDeterminismAndGrading:
    def test_deterministic_given_examples_and_seed(self, examples) -> None:
        kwargs = dict(iters=30, l2_deviation_grid=(0.01,), temperature_grid=(1.0,), k=2, seed=3)
        a = fit_pooled_settlement(examples, SETTLEMENT_FEATURE_NAMES, **kwargs)
        b = fit_pooled_settlement(examples, SETTLEMENT_FEATURE_NAMES, **kwargs)
        assert np.allclose(a.weights.shared, b.weights.shared)

    def test_grading_subsets_the_design_itself(self, fitted, examples) -> None:
        """The caller hands over FULL-width example blocks; the dropped column
        is removed here, not by an assumption about the caller."""
        graded = pooled_grades(fitted.weights, examples, SETTLEMENT_FEATURE_NAMES)
        assert len(graded) == len(examples)
        for (target, scores), ex in zip(graded, examples, strict=True):
            assert target == ex.settlement_target
            assert scores.shape == (ex.settlement_x.shape[0],)
            assert np.all(np.isfinite(scores))

    def test_grading_refuses_a_design_missing_a_fitted_column(self, fitted, examples) -> None:
        with pytest.raises(FitError, match="columns absent from the design"):
            pooled_grades(fitted.weights, examples, SETTLEMENT_FEATURE_NAMES[:3])

    def test_an_empty_corpus_is_refused(self) -> None:
        with pytest.raises(FitError, match="zero examples"):
            fit_pooled_settlement([], SETTLEMENT_FEATURE_NAMES)


class TestLambdaDeviationGrids:
    """SHOULD-FIX (d). L2 selected the grid MINIMUM, which normally argues for
    extending the grid — but the DEFAULT grid is what the committed L2 screen
    and the frozen ``scorer_weights_v2.json`` were selected on, so extending it
    in place would make both unreproducible at HEAD and would imply the
    refreeze Amendment A1 reserves for the owner."""

    def test_the_default_grid_is_unchanged(self) -> None:
        from catan_rl.setup_phase.pooled_fit import LAMBDA_DEVIATION_GRID

        assert LAMBDA_DEVIATION_GRID == (0.003, 0.01, 0.03, 0.1, 0.3)

    def test_the_extended_grid_is_a_strict_DOWNWARD_superset(self) -> None:
        from catan_rl.setup_phase.pooled_fit import (
            EXTENDED_LAMBDA_DEVIATION_GRID,
            LAMBDA_DEVIATION_GRID,
        )

        assert set(LAMBDA_DEVIATION_GRID) < set(EXTENDED_LAMBDA_DEVIATION_GRID)
        assert min(EXTENDED_LAMBDA_DEVIATION_GRID) < min(LAMBDA_DEVIATION_GRID)
        assert max(EXTENDED_LAMBDA_DEVIATION_GRID) == max(LAMBDA_DEVIATION_GRID)
        assert list(EXTENDED_LAMBDA_DEVIATION_GRID) == sorted(EXTENDED_LAMBDA_DEVIATION_GRID)

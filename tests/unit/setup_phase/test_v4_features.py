"""L2's seven v4 columns, pinned by hand (V4-D1 / acceptance criterion 2).

Every expected number below is derived in the docstring beside it from the
seed-42 board and a stated pick sequence, so a reader can re-derive it without
running anything — the same standard the v3 block is held to.

The fixture position is chosen, not convenient. It is the ONLY configuration in
which all seven columns are simultaneously non-degenerate: the acting seat holds
a resource strictly between zero and the coverage cap (brick, 2 pips), which is
what ``grant_hardness`` is about, and a resource above the cap (wood, 4 pips),
which is what separates "coverage" from "pips".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from catan_rl.labeling.scenario_gen import ScenarioGenerator
from catan_rl.setup_phase.scorer_features import (
    BUILDER_RESOURCES,
    COVERAGE_CAP,
    ENGINE_RESOURCES,
    PILOT_FEATURE_NAMES,
    SETTLEMENT_FEATURE_NAMES,
    V4_EXTRA_FEATURE_NAMES,
    V4_SETTLEMENT_FEATURE_NAMES,
    SetupContext,
    adjacent_to_own_prior,
    all_settlement_features_v4,
    settlement_features,
    settlement_features_v4,
    v4_extra_features,
)

SEED = 42

POOLED_V2 = Path(__file__).resolve().parents[3] / "data" / "setup_phase" / "scorer_weights_v2.json"


def _first_edge(scenario, vertex: int) -> int:
    return int(np.flatnonzero(scenario.compute_legal_road_edges(vertex))[0])


@pytest.fixture()
def pos4() -> SetupContext:
    """Seed 42, draft position 4, acting seat 0 with ONE prior settlement at v2.

    Pick sequence: seat 0 takes v2 (pos 1), seat 1 takes v0 then v4 (pos 2, 3),
    and seat 0 is back on. ``own_pips`` is therefore v2's yield alone:

        WOOD 4, BRICK 2, WHEAT 0, ORE 0, SHEEP 0   (Charlesworth order)

    Wood is ABOVE the coverage cap of 3, brick is strictly between 0 and 3, and
    the three OWS resources are at zero — one of each case the seven columns
    distinguish.
    """
    gen = ScenarioGenerator(seed=SEED)
    scenario = gen.current()
    assert scenario is not None
    gen.apply(2, _first_edge(scenario, 2))
    for vertex in (0, 4):
        scenario = gen.current()
        assert scenario is not None
        gen.apply(vertex, _first_edge(scenario, vertex))
    scenario = gen.current()
    assert scenario is not None
    assert scenario.draft_position == 4 and int(scenario.acting_player_idx) == 0
    return SetupContext.build(
        gen._board, scenario.prior_picks, 0, scenario.legal_settlement_corners
    )


def _v4(ctx: SetupContext, vertex: int, name: str) -> float:
    return float(v4_extra_features(ctx, vertex)[V4_EXTRA_FEATURE_NAMES.index(name)])


class TestFixturePremises:
    def test_the_seat_holds_the_three_cases_the_columns_distinguish(
        self, pos4: SetupContext
    ) -> None:
        assert list(pos4.own_pips) == [4.0, 2.0, 0.0, 0.0, 0.0]
        assert pos4.own_vertices == (2,)

    def test_vertex_7_yields_wood_5_brick_2_sheep_3(self, pos4: SetupContext) -> None:
        assert list(pos4.pips[7]) == [5.0, 2.0, 0.0, 0.0, 3.0]


class TestCoverageSplit:
    """``min(prior + gained, 3) - min(prior, 3)``, summed per group."""

    def test_builders_coverage_counts_only_what_is_under_the_cap(self, pos4: SetupContext) -> None:
        # WOOD: prior 4 is already at/over the cap -> min(9,3) - min(4,3) = 0.
        # BRICK: min(2+2, 3) - min(2, 3) = 3 - 2 = 1.
        assert _v4(pos4, 7, "new_coverage_pips_builders") == 1.0

    def test_engine_coverage_is_the_ows_half(self, pos4: SetupContext) -> None:
        # WHEAT 0, ORE 0 unchanged; SHEEP min(0+3,3) - 0 = 3.
        assert _v4(pos4, 7, "new_coverage_pips_engine") == 3.0

    def test_the_split_is_wood_brick_against_ows(self) -> None:
        assert BUILDER_RESOURCES == ("WOOD", "BRICK")
        assert ENGINE_RESOURCES == ("WHEAT", "ORE", "SHEEP")
        assert set(BUILDER_RESOURCES).isdisjoint(ENGINE_RESOURCES)
        assert COVERAGE_CAP == 3.0

    def test_coverage_is_not_the_same_column_as_n_new_resources(self, pos4: SetupContext) -> None:
        """The point of the pip scaling: a first 3-pip sheep and a first 1-pip
        sheep are ONE new resource each and are not the same pick."""
        assert _v4(pos4, 7, "new_coverage_pips_engine") == 3.0
        n_new = float(
            settlement_features(pos4, 7)[SETTLEMENT_FEATURE_NAMES.index("n_new_resources")]
        )
        assert n_new == 1.0  # sheep only
        assert "n_new_resources" in SETTLEMENT_FEATURE_NAMES  # KEPT, not replaced


class TestEngineMagnitudeAndBilinear:
    def test_engine_pips_after_is_UNCAPPED_and_includes_the_prior(self, pos4: SetupContext) -> None:
        # WHEAT 0+0, ORE 0+0, SHEEP 0+3 -> 3.0. Uncapped on purpose: this is a
        # magnitude, not a coverage question, and a third capped column would
        # leave the bilinear multiplying two near-duplicates.
        assert _v4(pos4, 7, "engine_pips_after") == 3.0

    def test_the_interaction_is_the_raw_product_of_the_two_main_effects(
        self, pos4: SetupContext
    ) -> None:
        row = v4_extra_features(pos4, 7)
        builders = row[V4_EXTRA_FEATURE_NAMES.index("new_coverage_pips_builders")]
        engine = row[V4_EXTRA_FEATURE_NAMES.index("engine_pips_after")]
        product = row[
            V4_EXTRA_FEATURE_NAMES.index("new_coverage_pips_builders_x_engine_pips_after")
        ]
        assert product == pytest.approx(builders * engine) == pytest.approx(3.0)

    def test_both_main_effects_are_present_in_the_design(self) -> None:
        """V4-D1: raw bilinear WITH both main effects. An interaction whose
        marginals are absent is not conditionality, it is a re-parameterised
        main effect wearing a product's name."""
        assert "new_coverage_pips_builders" in V4_EXTRA_FEATURE_NAMES
        assert "engine_pips_after" in V4_EXTRA_FEATURE_NAMES

    @pytest.mark.skipif(not POOLED_V2.is_file(), reason="no frozen primary here")
    def test_both_main_effects_are_present_in_the_FITTED_design(self) -> None:
        """The NAMES tuple is not the design anything was fitted on.

        An earlier cut of the screens let check (a) — exact collinearity — drop
        ``engine_pips_after``, and the frozen primary shipped the interaction
        with one of its two ratified main effects absent: the exact form V4-D1
        forbade, on the artifact Tier 2 is labeled against. A test that reads
        only ``V4_EXTRA_FEATURE_NAMES`` passed the whole time.
        """
        payload = json.loads(POOLED_V2.read_text())
        fitted = set(payload["settlement"]["feature_names"])
        if "new_coverage_pips_builders_x_engine_pips_after" not in fitted:
            pytest.skip("the frozen primary does not carry the bilinear term")
        assert "new_coverage_pips_builders" in fitted
        assert "engine_pips_after" in fitted

    def test_no_clip_gate_and_no_fitted_gate_column_shipped(self) -> None:
        """Non-goal: no fitted nonlinear gates, linear-in-parameters only."""
        assert not any("clip" in n or "gate" in n for n in V4_SETTLEMENT_FEATURE_NAMES)


class TestAdjacentToOwnPrior:
    """Hop distance 2, pinned by HAND — not by an assertion against
    ``_hop_distances``, which would pass for any definition of distance the
    module happened to implement."""

    def test_the_hand_enumerated_hop_2_neighbourhood_of_vertex_2(self, pos4: SetupContext) -> None:
        # v2's direct neighbours on the seed-42 board are v1, v3 and v8; the
        # vertices exactly two roads out are {0, 4, 7, 9, 10, 12}.
        two_hops = {v for v in range(54) if int(pos4.distances[2, v]) == 2}
        assert two_hops == {0, 4, 7, 9, 10, 12}

    def test_a_vertex_two_hops_from_the_seat_s_own_settlement_scores_one(
        self, pos4: SetupContext
    ) -> None:
        assert int(pos4.distances[7, 2]) == 2
        assert _v4(pos4, 7, "adjacent_to_own_prior") == 1.0

    def test_a_vertex_three_hops_out_scores_zero(self, pos4: SetupContext) -> None:
        assert int(pos4.distances[8, 2]) == 3
        assert _v4(pos4, 8, "adjacent_to_own_prior") == 0.0

    def test_a_seat_with_no_prior_settlement_scores_zero_everywhere(self) -> None:
        gen = ScenarioGenerator(seed=SEED)
        scenario = gen.current()
        assert scenario is not None
        ctx = SetupContext.build(gen._board, [], 0, scenario.legal_settlement_corners)
        assert ctx.own_vertices == ()
        assert all(adjacent_to_own_prior(ctx, v) == 0.0 for v in range(54))


class TestGrantColumns:
    def test_grant_wood_and_brick_needs_BOTH(self, pos4: SetupContext) -> None:
        assert list(pos4.pips[7])[:2] == [5.0, 2.0]
        assert _v4(pos4, 7, "grant_wood_and_brick") == 1.0
        # v30 on this board yields ORE and SHEEP only.
        assert _v4(pos4, 30, "grant_wood_and_brick") == 0.0

    def test_grant_hardness_is_the_partial_coverage_remainder_only(
        self, pos4: SetupContext
    ) -> None:
        """``Σ_{R: 0 < own_prior[R] < 3} (3 - own_prior[R]) * produces[R]``.

        Only BRICK is strictly between zero and the cap (2 pips), and v7
        produces brick, so the sum is 3 - 2 = 1. WOOD is over the cap and
        contributes nothing; the three OWS resources are at zero and are
        ``n_new_resources``' business, not this column's.
        """
        assert _v4(pos4, 7, "grant_hardness") == 1.0

    def test_a_resource_at_zero_contributes_nothing_to_hardness(self, pos4: SetupContext) -> None:
        # v30 produces ORE and SHEEP, both at zero for this seat, and no brick.
        assert list(pos4.pips[30]) == [0.0, 0.0, 0.0, 1.0, 4.0]
        assert _v4(pos4, 30, "grant_hardness") == 0.0


class TestDesignShape:
    def test_v4_is_v3_then_the_seven_new_columns_in_order(self) -> None:
        assert V4_SETTLEMENT_FEATURE_NAMES == SETTLEMENT_FEATURE_NAMES + V4_EXTRA_FEATURE_NAMES
        assert len(V4_SETTLEMENT_FEATURE_NAMES) == 23

    def test_the_append_is_what_keeps_ac3_continuity_working(self) -> None:
        """``PILOT_FEATURE_NAMES`` must stay an exact subset of BOTH designs."""
        assert set(PILOT_FEATURE_NAMES) <= set(SETTLEMENT_FEATURE_NAMES)
        assert set(PILOT_FEATURE_NAMES) <= set(V4_SETTLEMENT_FEATURE_NAMES)

    def test_the_v4_row_is_the_v3_row_then_the_extras(self, pos4: SetupContext) -> None:
        row = settlement_features_v4(pos4, 7)
        assert row.shape == (23,)
        assert np.array_equal(row[:16], settlement_features(pos4, 7))
        assert np.array_equal(row[16:], v4_extra_features(pos4, 7))

    def test_illegal_rows_stay_all_zero(self, pos4: SetupContext) -> None:
        block = all_settlement_features_v4(pos4)
        assert block.shape == (54, 23)
        for v in np.flatnonzero(~pos4.legal_settlements):
            assert not block[v].any()

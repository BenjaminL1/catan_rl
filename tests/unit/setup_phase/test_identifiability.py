"""V4-D2's identifiability suite, on planted defects and on the real design.

Two halves. The first plants each defect the suite exists to catch in a
hand-built matrix, so the thresholds are pinned against known answers. The
second runs the suite over the SHIPPED settlement design and pins the two
measured facts that make the pos-3/4 degeneracy a measurement rather than a
claim — that ``n_hexes_x_second`` is identically zero at positions 1-2 and
byte-identical to ``n_adjacent_hexes`` at 3-4.
"""

from __future__ import annotations

import numpy as np
import pytest

from catan_rl.setup_phase.identifiability import (
    EFFECTIVE_EXAMPLE_FLOOR,
    EXACT_COLLINEARITY_TOL,
    NEAR_EXACT_MIN_RESIDUAL,
    IdentifiabilityError,
    effective_example_fraction,
    identifiability_report,
    relative_residual,
    variance_inflation_factors,
    within_example_centred,
)

RNG = np.random.default_rng(20260824)


def _blocks(n_examples: int, n_candidates: int, columns) -> list[np.ndarray]:
    """One block per example; ``columns`` builds each block from a base draw."""
    out = []
    for _ in range(n_examples):
        base = RNG.normal(size=(n_candidates, 2))
        out.append(np.column_stack([*[base[:, i] for i in range(2)], *columns(base)]))
    return out


class TestWithinExampleCentring:
    def test_a_column_constant_within_every_example_centres_to_zero(self) -> None:
        """The softmax cannot see a per-example constant, so neither may the suite."""
        blocks = [np.column_stack([RNG.normal(size=4), np.full(4, float(k))]) for k in range(6)]
        centred = within_example_centred(blocks)
        assert np.allclose(centred[:, 1], 0.0)
        # Pooled, that same column varies a great deal — which is exactly why a
        # pooled statistic cannot answer the identifiability question.
        pooled = np.concatenate(blocks, axis=0)
        assert pooled[:, 1].std() > 1.0

    def test_ragged_blocks_are_refused(self) -> None:
        with pytest.raises(IdentifiabilityError, match="disagree on column count"):
            within_example_centred([np.zeros((3, 2)), np.zeros((3, 3))])

    def test_empty_is_refused(self) -> None:
        with pytest.raises(IdentifiabilityError, match="empty"):
            within_example_centred([])


class TestPlantedDefects:
    def test_an_exact_duplicate_column_is_caught_by_check_a(self) -> None:
        blocks = _blocks(20, 5, lambda base: [base[:, 0]])
        report = identifiability_report(blocks, [1] * 20, ("a", "b", "dup"), new_columns=("dup",))
        assert report["exact_collinearity"]
        assert {f["column"] for f in report["exact_collinearity"]} == {"a", "dup"}
        for finding in report["exact_collinearity"]:
            assert finding["relative_residual"] < EXACT_COLLINEARITY_TOL
        assert report["passes"] is False

    def test_a_0_95_collinear_column_passes_a_and_is_caught_by_b(self) -> None:
        """The ``grant_hardness`` case: not exactly collinear, and still not
        carrying its own information."""
        blocks = _blocks(40, 6, lambda base: [base[:, 0] + 0.02 * RNG.normal(size=base.shape[0])])
        report = identifiability_report(blocks, [1] * 40, ("a", "b", "near"), new_columns=("near",))
        assert not report["exact_collinearity"]  # check (a) is silent
        detail = report["new_columns"]["near"]["by_position"]["1"]
        assert detail["relative_residual"] < NEAR_EXACT_MIN_RESIDUAL
        assert detail["near_exact_ok"] is False
        assert report["passes"] is False

    def test_a_within_example_constant_column_is_caught_by_c_not_by_b(self) -> None:
        """The ``n_hexes_x_second`` case. A column constant within every example
        is also uncorrelated with everything, so its residual reads high — the
        residual check ALONE would wave it through."""
        blocks = [
            np.column_stack([RNG.normal(size=5), RNG.normal(size=5), np.full(5, 3.0)])
            for _ in range(30)
        ]
        report = identifiability_report(blocks, [1] * 30, ("a", "b", "flat"), new_columns=("flat",))
        detail = report["new_columns"]["flat"]["by_position"]["1"]
        assert detail["effective_example_fraction"] == 0.0
        assert detail["effective_examples_ok"] is False
        assert report["passes"] is False
        # And it is NOT reported as exactly collinear: nothing reconstructs it.
        assert not report["exact_collinearity"]

    def test_a_genuinely_new_column_passes_every_bound_check(self) -> None:
        blocks = _blocks(40, 6, lambda base: [RNG.normal(size=base.shape[0])])
        report = identifiability_report(
            blocks, [1] * 40, ("a", "b", "fresh"), new_columns=("fresh",)
        )
        detail = report["new_columns"]["fresh"]["by_position"]["1"]
        assert detail["relative_residual"] >= NEAR_EXACT_MIN_RESIDUAL
        assert detail["effective_example_fraction"] >= EFFECTIVE_EXAMPLE_FLOOR
        assert report["passes"] is True


class TestPerPositionScoping:
    def test_a_column_is_only_bound_at_the_positions_it_claims(self) -> None:
        """A column may legitimately be dead at positions it does not claim —
        that is what ``claimed_positions`` is for. It must still be bound where
        it DOES claim to speak."""
        live = [
            np.column_stack([RNG.normal(size=5), RNG.normal(size=5), RNG.normal(size=5)])
            for _ in range(20)
        ]
        dead = [
            np.column_stack([RNG.normal(size=5), RNG.normal(size=5), np.zeros(5)])
            for _ in range(20)
        ]
        blocks = live + dead
        positions = [3] * 20 + [1] * 20
        names = ("a", "b", "second_only")
        unscoped = identifiability_report(blocks, positions, names, new_columns=names[2:])
        assert unscoped["passes"] is False  # dead at position 1
        scoped = identifiability_report(
            blocks,
            positions,
            names,
            new_columns=names[2:],
            claimed_positions={"second_only": (3,)},
        )
        assert scoped["passes"] is True
        assert scoped["new_columns"]["second_only"]["claimed_positions"] == [3]


class TestVifIsPublishedNeverBound:
    def test_vif_is_reported_with_its_caveat_and_reads_no_verdict(self) -> None:
        """A structurally-collinear block must not fail the suite: the ratified
        five-column pip block reads 40-75 by construction."""
        blocks = []
        for _ in range(30):
            shared = RNG.normal(size=6)
            blocks.append(
                np.column_stack(
                    [shared + 0.05 * RNG.normal(size=6) for _ in range(3)] + [RNG.normal(size=6)]
                )
            )
        names = ("p1", "p2", "p3", "fresh")
        report = identifiability_report(blocks, [1] * 30, names, new_columns=("fresh",))
        vif = report["positions"]["1"]["measurement"]["vif"]
        assert vif["p1"] > 10.0  # structurally inflated
        assert "PUBLISHED ONLY" in report["positions"]["1"]["measurement"]["caveat"]
        assert report["passes"] is True  # and it did not fail anything

    def test_an_exactly_collinear_column_reads_infinite_vif(self) -> None:
        blocks = _blocks(20, 5, lambda base: [base[:, 0]])
        centred = within_example_centred(blocks)
        vif = variance_inflation_factors(centred, ("a", "b", "dup"))
        assert np.isinf(vif["dup"])

    def test_a_flat_column_reads_vif_one_rather_than_a_division_by_zero(self) -> None:
        blocks = [np.column_stack([RNG.normal(size=4), np.full(4, 2.0)]) for _ in range(10)]
        vif = variance_inflation_factors(within_example_centred(blocks), ("a", "flat"))
        assert vif["flat"] == 1.0


class TestPrimitives:
    def test_relative_residual_of_a_flat_column_is_zero_not_nan(self) -> None:
        centred = within_example_centred([np.column_stack([np.arange(4.0), np.zeros(4)])])
        assert relative_residual(centred, 1) == 0.0

    def test_effective_example_fraction_counts_examples_not_rows(self) -> None:
        blocks = [np.array([[1.0], [2.0]]), np.array([[3.0], [3.0]])]
        assert effective_example_fraction(blocks, 0) == 0.5

    def test_mismatched_positions_are_refused(self) -> None:
        with pytest.raises(IdentifiabilityError, match="example blocks but"):
            identifiability_report([np.zeros((2, 1))], [1, 2], ("a",))

    def test_an_unknown_new_column_is_refused(self) -> None:
        with pytest.raises(IdentifiabilityError, match="not in the design"):
            identifiability_report([np.zeros((2, 1))], [1], ("a",), new_columns=("b",))


# ---------------------------------------------------------------------------
# The suite run over the SHIPPED design
# ---------------------------------------------------------------------------
def _design_by_position(seeds, n_candidates_cap: int | None = None):
    """Real per-example settlement blocks, walking the snake draft on ``seeds``.

    Picks are taken deterministically (first legal vertex, first legal edge) —
    the point is the DESIGN MATRIX, not the quality of the play, and a fixed
    walk keeps the measurement reproducible.
    """
    from catan_rl.labeling.scenario_gen import ScenarioGenerator
    from catan_rl.setup_phase.scorer_features import SetupContext, all_settlement_features

    blocks: list[np.ndarray] = []
    positions: list[int] = []
    for seed in seeds:
        gen = ScenarioGenerator(seed=int(seed))
        while (scenario := gen.current()) is not None:
            ctx = SetupContext.build(
                gen._board,
                scenario.prior_picks,
                int(scenario.acting_player_idx),
                scenario.legal_settlement_corners,
            )
            legal = np.flatnonzero(ctx.legal_settlements)
            block = all_settlement_features(ctx)[legal]
            if n_candidates_cap is not None:
                block = block[:n_candidates_cap]
            blocks.append(block)
            positions.append(int(scenario.draft_position))
            vertex = int(legal[0])
            edges = np.flatnonzero(scenario.compute_legal_road_edges(vertex))
            gen.apply(vertex, int(edges[0]))
    return blocks, positions


class TestTheShippedDegeneracyIsMeasuredNotClaimed:
    """``n_hexes_x_second`` carries ZERO independent information at EVERY
    position — the pos-3/4 degeneracy recorded in the spec's provenance is in
    fact total.

    ``is_second_settlement`` is ``len(own) >= 1`` and the snake order is
    ``(0, 1, 1, 0)``, so the flag is False at positions 1-2 and True at 3-4 BY
    CONSTRUCTION. The column is therefore identically zero at 1-2 (check (c)
    fails at 0.0 effective examples) and byte-identical to ``n_adjacent_hexes``
    at 3-4 (check (a) fires). That is the measurement behind V4-D2's decision
    to drop the column from the per-position design rather than let a pooled
    fit publish an arbitrary weight split.
    """

    @pytest.fixture(scope="class")
    def design(self):
        return _design_by_position(range(101, 107))

    def test_the_column_is_identically_zero_at_positions_1_and_2(self, design) -> None:
        from catan_rl.setup_phase.scorer_features import SETTLEMENT_FEATURE_NAMES

        blocks, positions = design
        col = SETTLEMENT_FEATURE_NAMES.index("n_hexes_x_second")
        early = [b for b, p in zip(blocks, positions, strict=True) if p in (1, 2)]
        assert early
        assert all(np.all(b[:, col] == 0.0) for b in early)
        assert effective_example_fraction(early, col) == 0.0

    def test_the_column_is_byte_identical_to_n_adjacent_hexes_at_3_and_4(self, design) -> None:
        from catan_rl.setup_phase.scorer_features import SETTLEMENT_FEATURE_NAMES

        blocks, positions = design
        col = SETTLEMENT_FEATURE_NAMES.index("n_hexes_x_second")
        ref = SETTLEMENT_FEATURE_NAMES.index("n_adjacent_hexes")
        late = [b for b, p in zip(blocks, positions, strict=True) if p in (3, 4)]
        assert late
        assert max(float(np.abs(b[:, col] - b[:, ref]).max()) for b in late) == 0.0

    def test_the_suite_reports_the_defect_at_every_position(self, design) -> None:
        from catan_rl.setup_phase.scorer_features import SETTLEMENT_FEATURE_NAMES

        blocks, positions = design
        report = identifiability_report(
            blocks,
            positions,
            SETTLEMENT_FEATURE_NAMES,
            new_columns=("n_hexes_x_second",),
        )
        detail = report["new_columns"]["n_hexes_x_second"]["by_position"]
        assert detail["1"]["effective_examples_ok"] is False
        assert detail["2"]["effective_examples_ok"] is False
        assert detail["3"]["near_exact_ok"] is False
        assert detail["4"]["near_exact_ok"] is False
        assert report["new_columns"]["n_hexes_x_second"]["passes"] is False

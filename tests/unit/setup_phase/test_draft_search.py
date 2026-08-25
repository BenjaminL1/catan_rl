"""L3 draft-search (``v4d``): global-RNG safety, POV-neutral leaf, hand backups.

Acceptance criterion 5 in full. The three properties pinned here are the three
the design can silently lose:

* the search must not reseed the interpreter (``ScenarioGenerator.__init__``
  calls ``random.seed`` and ``np.random.seed``, which are PROCESS-GLOBAL);
* the leaf must be the POV-neutral pinned-yield value, not the fitted model;
* the backup must be the minimax the docstring claims, checkable by hand at
  ``K=2`` and depth <= 2.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import pytest

from catan_rl.labeling.scenario_gen import ScenarioGenerator
from catan_rl.setup_phase.analytic_value import vertex_yield
from catan_rl.setup_phase.draft_search import (
    DEFAULT_BEAM_WIDTH,
    DraftSearchConfig,
    DraftSearchError,
    _context,
    _ordered_candidates,
    _road_argmax,
    completed_set_value,
    root_scores,
    root_values,
)
from catan_rl.setup_phase.resource_weights import CHARLESWORTH_V0
from catan_rl.setup_phase.scorer import ScorerWeights
from catan_rl.setup_phase.scorer_features import (
    ROAD_FEATURE_NAMES,
    SETTLEMENT_FEATURE_NAMES,
)

SEED = 42


def _wheat_only_head() -> ScorerWeights:
    """A one-column settlement head: score = wheat pips.

    Deliberately trivial. The tests here are about the SEARCH, and a head whose
    ordering a reader can recompute from the board is what makes the beam
    membership — and therefore the backup — checkable by hand.
    """
    d = len(SETTLEMENT_FEATURE_NAMES)
    w = np.zeros(d)
    w[SETTLEMENT_FEATURE_NAMES.index("pips_wheat")] = 1.0
    return ScorerWeights(SETTLEMENT_FEATURE_NAMES, w, np.zeros(d), np.ones(d))


def _flat_road_head() -> ScorerWeights:
    return ScorerWeights(ROAD_FEATURE_NAMES, np.zeros(3), np.zeros(3), np.ones(3))


@pytest.fixture()
def heads() -> tuple[ScorerWeights, ScorerWeights]:
    return _wheat_only_head(), _flat_road_head()


class TestGlobalRngIsUntouched:
    """``copy.deepcopy`` of the generator, never a fresh ``ScenarioGenerator``.

    ``ScenarioGenerator.__init__`` calls ``random.seed(...)`` and
    ``np.random.seed(...)``. A search that re-initialised one per node would
    reseed the whole interpreter thousands of times mid-run — and would do it
    invisibly, since the search's own output is deterministic either way.
    """

    def test_a_full_search_leaves_both_global_rng_states_bit_identical(self, heads) -> None:
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        random.seed(1234)
        np.random.seed(1234)
        before_py = random.getstate()
        before_np = np.random.get_state()

        root_values(gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=2))

        after_np = np.random.get_state()
        assert random.getstate() == before_py
        assert after_np[0] == before_np[0]
        assert np.array_equal(after_np[1], before_np[1])
        assert after_np[2:] == before_np[2:]

    def test_constructing_a_generator_DOES_move_the_global_state(self) -> None:
        """The premise of the test above, stated rather than assumed."""
        random.seed(1234)
        before = random.getstate()
        ScenarioGenerator(seed=SEED)
        assert random.getstate() != before


class TestPovNeutralLeaf:
    def test_the_leaf_is_the_pinned_charlesworth_yield_difference(self) -> None:
        gen = ScenarioGenerator(seed=SEED)
        picks = []
        for vertex in (18, 13, 0, 2):
            scenario = gen.current()
            assert scenario is not None
            edge = int(np.flatnonzero(scenario.compute_legal_road_edges(vertex))[0])
            gen.apply(vertex, edge)
            picks = gen._prior_picks
        assert gen.current() is None  # the draft really is finished

        yields = {v: float(vertex_yield(gen._board, v, CHARLESWORTH_V0)) for v in (18, 13, 0, 2)}
        seat0 = [p.settlement_vertex for p in picks if p.player == 0]
        seat1 = [p.settlement_vertex for p in picks if p.player == 1]
        expected = sum(yields[v] for v in seat0) - sum(yields[v] for v in seat1)
        assert completed_set_value(gen._board, picks, 0) == pytest.approx(expected)

    def test_it_is_seat_antisymmetric(self) -> None:
        """POV-neutral means the same board reads as the negative from the other
        seat. ``own_value``'s missing-resource bonus is deliberately NOT used
        here — it is a seat PREFERENCE, and a leaf built on it would disagree
        with itself under a seat swap."""
        gen = ScenarioGenerator(seed=SEED)
        for vertex in (18, 13, 0, 2):
            scenario = gen.current()
            assert scenario is not None
            gen.apply(vertex, int(np.flatnonzero(scenario.compute_legal_road_edges(vertex))[0]))
        a = completed_set_value(gen._board, gen._prior_picks, 0)
        b = completed_set_value(gen._board, gen._prior_picks, 1)
        assert a == pytest.approx(-b)


class TestHandComputedBackups:
    """``K=2``, depth <= 2, on the seed-42 board with the wheat-only head."""

    def test_depth_1_is_just_the_signed_yield_of_the_root_pick(self, heads) -> None:
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        values = root_values(
            gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=1)
        )
        # Depth 1 stops before any reply, so the POV seat's set is one corner
        # and the opponent's is empty: value == yield(v). v18 is the board's
        # best corner at 12.0 pinned Charlesworth points.
        assert values[18] == pytest.approx(12.0)
        for vertex, value in values.items():
            assert value == pytest.approx(float(vertex_yield(gen._board, vertex, CHARLESWORTH_V0)))

    def test_depth_2_subtracts_the_opponent_s_best_reply_within_the_beam(self, heads) -> None:
        """Hand derivation for the root pick v18.

        The wheat-only head orders position-2 candidates by wheat pips; the top
        two legal corners after v18 is taken are v13 and v14, worth 9.7 and 9.4
        pinned points. Seat 1 is on move, so the backup MINIMISES the POV value
        and takes v13::

            value(18) = yield(18) - max(yield(13), yield(14))
                      = 12.0 - 9.7 = 2.3
        """
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        scenario = gen.current()
        assert scenario is not None
        ctx = _context(gen, scenario)

        child = copy.deepcopy(gen)
        child.apply(18, _road_argmax(ctx, scenario, 18, road))
        reply = child.current()
        assert reply is not None and int(reply.acting_player_idx) == 1
        beam = _ordered_candidates(_context(child, reply), settlement, "v3")[:2]
        assert beam == [13, 14]
        replies = [float(vertex_yield(child._board, v, CHARLESWORTH_V0)) for v in beam]
        assert replies == pytest.approx([9.7, 9.4])

        values = root_values(
            gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=2)
        )
        assert values[18] == pytest.approx(12.0 - 9.7)

    def test_a_wider_beam_can_only_hurt_the_maximiser_at_a_min_node(self, heads) -> None:
        """Monotonicity of a minimax over a growing candidate set — the cheapest
        available check that the min/max sense is not inverted."""
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        narrow = root_values(
            gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=2)
        )
        wide = root_values(
            gen, settlement, road, config=DraftSearchConfig(beam_width=5, max_depth=2)
        )
        assert all(wide[v] <= narrow[v] + 1e-9 for v in narrow)


class TestRootIsFullWidth:
    def test_every_legal_vertex_gets_a_finite_score(self, heads) -> None:
        """The exam grades the paired mean log-probability of the OWNER's pick.
        A pruned-away owner pick would be ``-inf``, which the gate refuses
        rather than averages — so the beam prunes the interior only."""
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        scores = root_scores(
            gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=2)
        )
        scenario = gen.current()
        assert scenario is not None
        legal = np.asarray(scenario.legal_settlement_corners, dtype=bool)
        assert scores.shape == (54,)
        assert np.all(np.isfinite(scores[legal]))
        assert np.all(np.isneginf(scores[~legal]))

    def test_the_temperature_divides_the_backed_up_values(self, heads) -> None:
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        plain = root_scores(
            gen, settlement, road, config=DraftSearchConfig(beam_width=2, max_depth=1)
        )
        warm = root_scores(
            gen,
            settlement,
            road,
            config=DraftSearchConfig(beam_width=2, max_depth=1, temperature=2.0),
        )
        finite = np.isfinite(plain)
        assert np.allclose(warm[finite], plain[finite] / 2.0)


class TestDeterminism:
    def test_the_same_inputs_give_the_same_values_twice(self, heads) -> None:
        settlement, road = heads
        cfg = DraftSearchConfig(beam_width=3, max_depth=2)
        a = root_values(ScenarioGenerator(seed=SEED), settlement, road, config=cfg)
        b = root_values(ScenarioGenerator(seed=SEED), settlement, road, config=cfg)
        assert a == b

    def test_ties_break_on_vertex_index(self, heads) -> None:
        """A flat head makes every candidate tie; the order must then be the
        vertex index, not whatever order the mask happened to be scanned in."""
        _settlement, _road = heads
        d = len(SETTLEMENT_FEATURE_NAMES)
        flat = ScorerWeights(SETTLEMENT_FEATURE_NAMES, np.zeros(d), np.zeros(d), np.ones(d))
        gen = ScenarioGenerator(seed=SEED)
        scenario = gen.current()
        assert scenario is not None
        order = _ordered_candidates(_context(gen, scenario), flat, "v3")
        assert order == sorted(order)


class TestRefusals:
    def test_a_finished_draft_has_no_root(self, heads) -> None:
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        for vertex in (18, 13, 0, 2):
            scenario = gen.current()
            assert scenario is not None
            gen.apply(vertex, int(np.flatnonzero(scenario.compute_legal_road_edges(vertex))[0]))
        with pytest.raises(DraftSearchError, match="already finished"):
            root_values(gen, settlement, road)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"beam_width": 0}, "beam_width must be"),
            ({"temperature": 0.0}, "temperature must be positive"),
            ({"max_depth": -1}, "max_depth must be"),
            ({"design": "v9"}, "unknown settlement design"),
        ],
    )
    def test_the_config_refuses_nonsense(self, kwargs, match) -> None:
        with pytest.raises(DraftSearchError, match=match):
            DraftSearchConfig(**kwargs)

    def test_the_default_beam_is_the_ratified_k(self) -> None:
        assert DEFAULT_BEAM_WIDTH == 8
        assert DraftSearchConfig().beam_width == 8


@pytest.mark.draft_search_full
class TestFullDepthPass:
    """The unbounded, ratified configuration. Opt-in: ``make draft-search-full``.

    MEASURED cost on an M1 Pro, one position-1 root at K=8 to the end of the
    draft: ~18 s (3942 expanded nodes at ~4.4 ms each — a ``SetupContext``
    build, a generator deepcopy and a feature block per node). The spec's
    ~12-minute estimate for a full-corpus pass is therefore optimistic; a
    272-example pass is closer to 25-40 minutes. Recorded rather than rounded.
    """

    def test_a_full_depth_position_1_search_completes_and_stays_finite(self, heads) -> None:
        settlement, road = heads
        gen = ScenarioGenerator(seed=SEED)
        values = root_values(gen, settlement, road, config=DraftSearchConfig(beam_width=8))
        scenario = gen.current()
        assert scenario is not None
        assert len(values) == int(np.asarray(scenario.legal_settlement_corners).sum())
        assert all(np.isfinite(v) for v in values.values())

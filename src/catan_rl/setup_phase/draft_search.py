"""L3 — draft-search (``v4d``): deterministic lookahead to the end of the draft.

The static heads answer "which corner looks best here". The snake draft asks
something else: picks 2-4 are worth what they leave you with once the OTHER
seat has replied. A choice model fit on single decisions cannot express that,
and the D4 miss clustering put 10.7% of DIFFERs in an order-swap class (18 of
51 position-2 misses, against a 13% coincidence rate) that is exactly what
lookahead is for.

Design, straight from V4-D1, with the reasons kept attached:

* **The leaf is a POV-NEUTRAL completed-set value under the pinned
  ``CHARLESWORTH_V0`` yield** — the acting seat's two settlements minus the
  opponent's, both scored by the same board-constant function. The FITTED
  choice model is the beam PRIOR and never the leaf. Using a choice model as a
  value function double-counts the denial columns: ``opponent_best_margin``
  already prices "what this does to them", so backing it up through a tree that
  also plays out their reply charges for the same effect twice.
* **Beam and backup are selected by DIFFERENT criteria**, which makes this a
  heuristic ORDERING and not a game value. Say so out loud rather than let a
  reader assume a minimax number means what a minimax number usually means.
* **The root is full-width.** The beam prunes the interior only. Every legal
  root candidate must receive a FINITE score, because the exam grades the
  paired mean log-probability of the owner's pick and a pruned-away owner pick
  would be ``-inf`` — which the gate refuses outright rather than average.
* **Cloning is ``copy.deepcopy``** of the generator, measured cheaper than
  re-initialising one (1.9 ms vs 4.5 ms) and, far more importantly, SAFE:
  ``ScenarioGenerator.__init__`` calls ``random.seed`` and ``np.random.seed``,
  which are PROCESS-GLOBAL. A search that re-initialised per node would reseed
  the interpreter thousands of times mid-run. A test pins that a full search
  leaves both global RNG states bit-identical.
* **Roads are fixed to the road-head argmax.** No road branching: the road
  multiplies the tree by three for a decision the D4 misses do not implicate.

Not under :mod:`catan_rl.search` — that package is on the vehicle-neutrality
denylist, and :mod:`catan_rl.setup_phase.scorer` must not import this module.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from catan_rl.labeling.scenario_gen import ScenarioGenerator
from catan_rl.setup_phase.analytic_value import vertex_yield
from catan_rl.setup_phase.resource_weights import CHARLESWORTH_V0
from catan_rl.setup_phase.scorer import ScorerWeights
from catan_rl.setup_phase.scorer_features import (
    SETTLEMENT_DESIGN_V3,
    SETTLEMENT_DESIGNS,
    SetupContext,
    all_road_features,
)

DEFAULT_BEAM_WIDTH: int = 8
"""V4-D1's ``K``. Applied at every ply BELOW the root (see the module
docstring); the root is scored full-width."""


class DraftSearchError(ValueError):
    """Raised when a search is asked for something it cannot do."""


@dataclass(frozen=True)
class DraftSearchConfig:
    """Everything that makes a search reproducible."""

    beam_width: int = DEFAULT_BEAM_WIDTH
    max_depth: int | None = None
    """Plies BELOW the root to expand, or ``None`` for "to the end of the
    draft". Present for the fixture tests, which pin hand-computed backups at
    ``K=2`` and depth <= 2 — a hand-checkable tree is the only kind whose
    backup can be verified rather than trusted."""

    temperature: float = 1.0
    """Root softmax temperature. V4-D1 binds this to be FITTED — "EVERY
    candidate on the ladder gets the same fitted-temperature treatment
    (parity)" — and the parity matters here more than anywhere else on the
    ladder, because these values are raw ``CHARLESWORTH_V0`` yield differences
    rather than standardised logits, and the selection metric (a paired mean
    log-probability) is not invariant to that scale.

    The default of ``1.0`` is the UNFITTED value and is for the fixture tests
    only. Every screening or grading caller must pass a temperature obtained
    from :func:`catan_rl.setup_phase.fit.fit_temperature` over PRE-EXAM roots;
    :func:`scripts/run_v4_retrospective_screens.py` does exactly that."""

    design: str = SETTLEMENT_DESIGN_V3
    """Which settlement design the BEAM PRIOR reads. Not the leaf: the leaf is
    the pinned Charlesworth yield and does not vary with the feature set."""

    def __post_init__(self) -> None:
        if self.beam_width < 1:
            raise DraftSearchError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.temperature <= 0.0:
            raise DraftSearchError(f"temperature must be positive, got {self.temperature}")
        if self.max_depth is not None and self.max_depth < 0:
            raise DraftSearchError(f"max_depth must be >= 0 or None, got {self.max_depth}")
        if self.design not in SETTLEMENT_DESIGNS:
            raise DraftSearchError(f"unknown settlement design {self.design!r}")


def completed_set_value(board: Any, prior_picks: Sequence[Any], pov_seat: int) -> float:
    """POV-neutral leaf: ``sum(pov yields) - sum(opponent yields)`` under the PINNED
    ``CHARLESWORTH_V0`` weighting.

    Neutral in the sense that matters: both sides are scored by the SAME
    board-constant function, so the number is a property of the finished draft
    rather than of whose turn it is. In particular it does NOT use
    ``own_value``'s missing-resource bonus, which is a seat-relative preference
    and would make the leaf disagree with itself under a seat swap.
    """
    total = 0.0
    for pick in prior_picks:
        yield_value = float(vertex_yield(board, int(pick.settlement_vertex), CHARLESWORTH_V0))
        total += yield_value if int(pick.player) == int(pov_seat) else -yield_value
    return total


def _context(gen: ScenarioGenerator, scenario: Any) -> SetupContext:
    return SetupContext.build(
        gen._board,
        scenario.prior_picks,
        int(scenario.acting_player_idx),
        scenario.legal_settlement_corners,
    )


def _ordered_candidates(ctx: SetupContext, settlement: ScorerWeights, design: str) -> list[int]:
    """Legal vertices, best static score first, ties by vertex index.

    The tie key ``(-score, vertex_index)`` is the whole determinism story: two
    corners with identical features are common on a symmetric board, and a sort
    that left them in mask order would make the beam depend on numpy's
    iteration rather than on the board.
    """
    _names, build_block = SETTLEMENT_DESIGNS[design]
    legal = np.flatnonzero(ctx.legal_settlements)
    if legal.size == 0:
        return []
    scores = settlement.score(build_block(ctx)[legal])
    order = sorted(range(legal.size), key=lambda i: (-float(scores[i]), int(legal[i])))
    return [int(legal[i]) for i in order]


def _road_argmax(ctx: SetupContext, scenario: Any, vertex: int, road: ScorerWeights) -> int:
    legal_edges = np.asarray(scenario.compute_legal_road_edges(vertex), dtype=bool)
    candidates = np.flatnonzero(legal_edges)
    if candidates.size == 0:
        raise DraftSearchError(f"vertex {vertex} has no legal setup road")
    scores = road.score(all_road_features(ctx, vertex, legal_edges)[candidates])
    best = sorted(range(candidates.size), key=lambda i: (-float(scores[i]), int(candidates[i])))[0]
    return int(candidates[best])


def _children_are_leaves(scenario: Any, config: DraftSearchConfig, depth: int) -> bool:
    """Would every child of this node be scored rather than expanded?

    If so the children need no clone at all. :func:`completed_set_value` is a
    SUM over picks, so a child's value is the parent's partial value plus the
    signed yield of the one corner being added — and the deepest ply is where
    almost all the clones live (it is the widest). Skipping it is what turns a
    ~62-second position-1 search into a ~1-second one, with a bit-identical
    result: the road choice cannot move a leaf value, because the leaf reads
    settlements only.
    """
    if int(scenario.draft_position) >= 4:
        return True
    return config.max_depth is not None and (depth + 1) >= config.max_depth


def _leaf_children(
    gen: ScenarioGenerator, scenario: Any, pov_seat: int, candidates: Sequence[int]
) -> dict[int, float]:
    base = completed_set_value(gen._board, gen._prior_picks, pov_seat)
    sign = 1.0 if int(scenario.acting_player_idx) == int(pov_seat) else -1.0
    return {
        int(v): base + sign * float(vertex_yield(gen._board, int(v), CHARLESWORTH_V0))
        for v in candidates
    }


def _backup(
    gen: ScenarioGenerator,
    pov_seat: int,
    settlement: ScorerWeights,
    road: ScorerWeights,
    config: DraftSearchConfig,
    depth: int,
) -> float:
    """Minimax backup of :func:`completed_set_value` over a beamed subtree.

    MIN when the opponent is on move, MAX when the POV seat is — the draft is
    zero-sum in the leaf's own units, so "they will take the best remaining
    corner" is the only assumption in here. Truncating at ``max_depth`` scores
    the partial draft, which is what makes the fixture trees hand-checkable.
    """
    scenario = gen.current()
    if scenario is None:
        return completed_set_value(gen._board, gen._prior_picks, pov_seat)
    if config.max_depth is not None and depth >= config.max_depth:
        return completed_set_value(gen._board, gen._prior_picks, pov_seat)

    ctx = _context(gen, scenario)
    candidates = _ordered_candidates(ctx, settlement, config.design)[: config.beam_width]
    if not candidates:
        return completed_set_value(gen._board, gen._prior_picks, pov_seat)

    maximising = int(scenario.acting_player_idx) == int(pov_seat)
    if _children_are_leaves(scenario, config, depth):
        values = _leaf_children(gen, scenario, pov_seat, candidates).values()
        return max(values) if maximising else min(values)
    best: float | None = None
    for vertex in candidates:
        edge = _road_argmax(ctx, scenario, vertex, road)
        child = copy.deepcopy(gen)
        child.apply(vertex, edge)
        value = _backup(child, pov_seat, settlement, road, config, depth + 1)
        if best is None or (value > best if maximising else value < best):
            best = value
    assert best is not None
    return best


def root_values(
    gen: ScenarioGenerator,
    settlement: ScorerWeights,
    road: ScorerWeights,
    *,
    config: DraftSearchConfig | None = None,
) -> dict[int, float]:
    """``legal vertex -> backed-up value`` for the position ``gen`` is at.

    FULL WIDTH at the root, deliberately: see the module docstring. The beam
    applies from the first reply onward.
    """
    cfg = config or DraftSearchConfig()
    scenario = gen.current()
    if scenario is None:
        raise DraftSearchError("the draft is already finished; there is no root to score")
    pov_seat = int(scenario.acting_player_idx)
    ctx = _context(gen, scenario)
    candidates = _ordered_candidates(ctx, settlement, cfg.design)
    if _children_are_leaves(scenario, cfg, 0):
        return _leaf_children(gen, scenario, pov_seat, candidates)
    out: dict[int, float] = {}
    for vertex in candidates:
        edge = _road_argmax(ctx, scenario, vertex, road)
        child = copy.deepcopy(gen)
        child.apply(vertex, edge)
        out[vertex] = _backup(child, pov_seat, settlement, road, cfg, 1)
    return out


def root_scores(
    gen: ScenarioGenerator,
    settlement: ScorerWeights,
    road: ScorerWeights,
    *,
    config: DraftSearchConfig | None = None,
) -> np.ndarray:
    """``(54,)`` scores; illegal vertices are ``-inf``.

    The same shape and the same masking convention
    :meth:`catan_rl.setup_phase.scorer.SetupScorer.score_vertices` uses, so
    every grading helper in :mod:`catan_rl.setup_phase.scorer` reads a
    draft-search root exactly as it reads a static one. Values are divided by
    the configured temperature, which is where the CV-fitted calibration lands.
    """
    cfg = config or DraftSearchConfig()
    out = np.full(54, -np.inf, dtype=np.float64)
    for vertex, value in root_values(gen, settlement, road, config=cfg).items():
        out[vertex] = value / cfg.temperature
    return out


__all__ = [
    "DEFAULT_BEAM_WIDTH",
    "DraftSearchConfig",
    "DraftSearchError",
    "completed_set_value",
    "root_scores",
    "root_values",
]

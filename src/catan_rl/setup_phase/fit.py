"""Masked-softmax fit of the setup scorer against the owner's labels (spec D2).

Two heads, fit independently:

* **settlement** — a softmax over the LEGAL vertices at each decision point,
  trained to put mass on the vertex the owner picked;
* **road** — a softmax over the legal setup edges given the owner's settlement.

The road head is FIT, not asserted. The "point at the expansion target" rule
the owner's theory suggests ships as :data:`ROAD_NULL_FEATURE` — a one-feature
null model the fit is REPORTED against. If the fitted head cannot beat it, that
is a finding about the theory, not a number to bury.

**Replay rows are excluded, by identity.** A D0 replay row carries
``replay_of``; it re-labels a position that is already in the corpus, so
fitting on both would double-count that position and quietly weight it by how
often the owner happened to replay it. The exclusion is a filter on
``replay_of is not None`` AND a hard refusal on any remaining duplicate
``(game_seed, draft_position)`` — the guard against a free-replay session
written before ``replay_of`` existed.

That refusal FIRES on the corpus as it stands today: the owner ran a free
replay before this code existed, so there are un-annotated duplicate positions.
The escape hatch is a named, recorded choice — ``duplicate_policy="first-labeled"``,
surfaced by ``scripts/fit_setup_scorer.py --on-duplicate first-labeled`` and
stamped into the artifact's provenance — never a silent de-duplication.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from catan_rl.labeling.dedup import (
    FIT_DUPLICATE_POLICIES,
    DuplicateLabelError,
    apply_duplicate_policy,
    exclude_replays,
)
from catan_rl.labeling.scenario_gen import Pick, Scenario, ScenarioGenerator
from catan_rl.setup_phase.draft_search import DraftSearchConfig, root_values
from catan_rl.setup_phase.scorer import (
    PickGrade,
    ScorerWeights,
    SetupScorer,
    grade_scores,
)
from catan_rl.setup_phase.scorer_features import (
    N_ROAD_FEATURES,
    ROAD_FEATURE_NAMES,
    SETTLEMENT_DESIGN_V3,
    SETTLEMENT_DESIGNS,
    SetupContext,
    all_road_features,
)

ROAD_NULL_FEATURE: str = "opens_best_vertex_value"
"""The single road feature that encodes "point at the expansion target". The
fitted road head is reported against a model that uses only this column."""

SETTLEMENT_CV_FOLDS: int = 5
"""Folds in the settlement head's OUT-OF-SAMPLE grouped-CV report (V4-D2 rider).

Same number and the same grouping as :data:`ROAD_NULL_FOLDS` — deliberately, so
that "grouped-CV NLL" names ONE protocol across both heads and a candidate
ladder cannot be compared on two different held-out schemes."""

ROAD_NULL_FOLDS: int = 5
"""Folds in the OUT-OF-SAMPLE comparison of the fitted road head against the
null.

In-sample, a 3-feature model essentially cannot lose to a 1-feature nested
special case of itself — the extra columns can always be driven to zero — so an
in-sample "the fit beats the null" is close to arithmetic rather than evidence.
D1 says the "point at the expansion target" rule is "the null hypothesis it must
beat", which only means something held out. Folds are grouped by ``game_seed``:
the four picks of one board share a board layout, so splitting them across
train and held-out would leak the very thing the road features read."""


class FitError(ValueError):
    """Raised when the label corpus cannot be turned into a fit."""


@dataclass(frozen=True)
class Example:
    """One decision point as two masked-softmax problems."""

    scenario_id: str
    game_seed: int
    draft_position: int
    settlement_x: np.ndarray
    settlement_candidates: np.ndarray
    settlement_target: int
    road_x: np.ndarray
    road_candidates: np.ndarray
    road_target: int
    road_null_x: np.ndarray


@dataclass
class FitResult:
    """The fitted scorer plus everything the artifact reports."""

    scorer: SetupScorer
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Corpus preparation
# ---------------------------------------------------------------------------
DUPLICATE_POLICIES: tuple[str, ...] = FIT_DUPLICATE_POLICIES
"""What the FIT accepts. ``keep`` is deliberately absent — see
:data:`catan_rl.labeling.dedup.FIT_DUPLICATE_POLICIES`."""


def training_rows(
    rows: Iterable[dict[str, Any]], *, duplicate_policy: str = "refuse"
) -> list[dict[str, Any]]:
    """Non-replay label rows, with duplicated decision points handled explicitly.

    ``duplicate_policy="refuse"`` (default) raises on any repeated
    ``(game_seed, draft_position)``. ``"first-labeled"`` keeps the earliest
    ``labeled_at`` row for each and drops the rest — the ONLY sanctioned way to
    fit over the pre-``replay_of`` free replay, and the caller is expected to
    record that it did so.

    The arithmetic lives in :mod:`catan_rl.labeling.dedup`, which is where the
    BC shard converter reads it from too. It is NOT shared by importing this
    module from there: ``bc`` consumes ``to_shard``, and a scorer package on
    that import path would invert the dependency direction.
    """
    try:
        kept, _dropped = apply_duplicate_policy(
            exclude_replays(rows), policy=duplicate_policy, allowed=DUPLICATE_POLICIES
        )
    except DuplicateLabelError as exc:
        raise FitError(str(exc)) from exc
    return kept


def replay_scenario(row: dict[str, Any]) -> tuple[ScenarioGenerator, Scenario]:
    """Rebuild the exact position a label row describes."""
    gen = ScenarioGenerator(seed=int(row["game_seed"]))
    for pick in row["prior_picks"]:
        p = Pick.from_dict(pick)
        gen.apply(p.settlement_vertex, p.road_edge)
    scenario = gen.current()
    if scenario is None:
        raise FitError(f"row {row['scenario_id']!r}: prior_picks exhausted the draft")
    if scenario.draft_position != int(row["draft_position"]):
        raise FitError(
            f"row {row['scenario_id']!r}: replayed to draft position "
            f"{scenario.draft_position} but the row claims {row['draft_position']}"
        )
    return gen, scenario


def context_for_row(row: dict[str, Any]) -> tuple[SetupContext, Scenario]:
    """``SetupContext`` + live scenario for one label row."""
    gen, scenario = replay_scenario(row)
    ctx = SetupContext.build(
        gen._board,
        scenario.prior_picks,
        int(scenario.acting_player_idx),
        scenario.legal_settlement_corners,
    )
    return ctx, scenario


def _subset_columns(feature_names: Sequence[str], subset: Sequence[str] | None) -> np.ndarray:
    if subset is None:
        return np.arange(len(feature_names))
    unknown = [n for n in subset if n not in feature_names]
    if unknown:
        raise FitError(f"unknown feature names in subset: {unknown}")
    return np.asarray([list(feature_names).index(n) for n in subset], dtype=np.int64)


def settlement_design(design: str) -> tuple[tuple[str, ...], Any]:
    """``(column names, block builder)`` for a named settlement design.

    Two designs exist: ``v3`` (the shipped sixteen columns, the DEFAULT
    everywhere) and ``v4`` (L2's twenty-three). A named design rather than a
    ``FEATURE_VERSION`` bump. Amendment A1.2 (2026-08-25) RATIFIES this
    dispatch: ``FEATURE_VERSION`` stays the BASE-DESIGN tag and each artifact
    names its own settlement design, with v1 and v2 both loadable at HEAD indefinitely (AC4
    strengthened, not weakened). Said plainly, because the amendment
    requires it: V4-D3 AS WRITTEN said the feature version bumps once L2 or
    L3 wins selection, L2 DID win, and this implementation did not bump it.
    The deviation was real and is legalized by A1.2 going forward — it was
    not spec-conformant when written.
    """
    try:
        return SETTLEMENT_DESIGNS[design]
    except KeyError:
        raise FitError(
            f"unknown settlement design {design!r}; expected one of {sorted(SETTLEMENT_DESIGNS)}"
        ) from None


def build_examples(
    rows: Iterable[dict[str, Any]],
    *,
    settlement_feature_subset: Sequence[str] | None = None,
    design: str = SETTLEMENT_DESIGN_V3,
) -> list[Example]:
    """Turn label rows into masked-softmax examples.

    ``settlement_feature_subset`` selects a COLUMN SUBSET of the chosen design
    matrix (used by acceptance criterion 3 to refit the pilot's 10 features on
    the pilot's split). It is a subset, never a second feature function.

    ``design`` selects WHICH design matrix — see :func:`settlement_design`.
    """
    settlement_names, build_block = settlement_design(design)
    cols = _subset_columns(settlement_names, settlement_feature_subset)
    null_col = ROAD_FEATURE_NAMES.index(ROAD_NULL_FEATURE)
    out: list[Example] = []
    for row in rows:
        ctx, scenario = context_for_row(row)
        vertex = int(row["settlement_vertex"])
        edge = int(row["road_edge"])
        if not bool(ctx.legal_settlements[vertex]):
            raise FitError(
                f"row {row['scenario_id']!r}: labeled settlement {vertex} is illegal "
                f"in the reconstructed position"
            )
        v_candidates = np.flatnonzero(ctx.legal_settlements)
        settle_x = build_block(ctx)[v_candidates][:, cols]

        legal_edges = np.asarray(scenario.compute_legal_road_edges(vertex), dtype=bool)
        if not bool(legal_edges[edge]):
            raise FitError(
                f"row {row['scenario_id']!r}: labeled road {edge} is illegal after "
                f"the labeled settlement at {vertex}"
            )
        e_candidates = np.flatnonzero(legal_edges)
        road_all = all_road_features(ctx, vertex, legal_edges)
        road_x = road_all[e_candidates]

        out.append(
            Example(
                scenario_id=str(row["scenario_id"]),
                game_seed=int(row["game_seed"]),
                draft_position=int(row["draft_position"]),
                settlement_x=settle_x,
                settlement_candidates=v_candidates,
                settlement_target=int(np.flatnonzero(v_candidates == vertex)[0]),
                road_x=road_x,
                road_candidates=e_candidates,
                road_target=int(np.flatnonzero(e_candidates == edge)[0]),
                road_null_x=road_x[:, [null_col]],
            )
        )
    return out


# ---------------------------------------------------------------------------
# The fit itself
# ---------------------------------------------------------------------------
def _standardise(blocks: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Pooled per-column mean / scale over every candidate row in the corpus.

    Standardising is not cosmetic here: the raw columns span pip counts (0-15)
    and 0/1 indicators, and a single L2 penalty over unscaled columns silently
    penalises the indicator weights ~100x less than the pip weights, which makes
    the "relational features got weight w" report unreadable.
    """
    pooled = np.concatenate(list(blocks), axis=0)
    mean = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    scale[scale <= 1e-9] = 1.0
    return mean, scale


def _fit_head(
    blocks: Sequence[np.ndarray],
    targets: Sequence[int],
    *,
    l2: float,
    iters: int,
    lr: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-batch Adam on the masked-softmax NLL. Deterministic given inputs."""
    if not blocks:
        raise FitError("cannot fit a head with zero examples")
    mean, scale = _standardise(blocks)
    z = [(b - mean) / scale for b in blocks]
    n_features = z[0].shape[1]
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1e-3, size=n_features)

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = float(len(z))
    for step in range(1, iters + 1):
        grad = 2.0 * l2 * w
        for x, target in zip(z, targets, strict=True):
            logits = x @ w
            logits -= logits.max()
            p = np.exp(logits)
            p /= p.sum()
            grad += (x.T @ p - x[target]) / n
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * grad * grad
        w = w - lr * (m / (1.0 - b1**step)) / (np.sqrt(v / (1.0 - b2**step)) + eps)
    return w, mean, scale


def _nll_and_agreement(
    weights: ScorerWeights, blocks: Sequence[np.ndarray], targets: Sequence[int]
) -> tuple[float, list[bool]]:
    nll = 0.0
    agree: list[bool] = []
    for x, target in zip(blocks, targets, strict=True):
        s = weights.score(x)
        m = s.max()
        nll += float(-(s[target] - m - np.log(np.exp(s - m).sum())))
        agree.append(int(np.argmax(s)) == int(target))
    return nll / max(1, len(blocks)), agree


def _seed_folds(examples: Sequence[Example], k: int) -> list[list[int]]:
    """Example indices split into ``k`` folds, grouped by ``game_seed``.

    Deterministic: seeds are sorted and dealt round-robin, so the same corpus
    always produces the same folds and a re-fit is comparable to the last one.
    Returns fewer than ``k`` folds when the corpus has fewer distinct boards,
    and an empty list when it has only one (there is nothing to hold out).

    ``k <= 0`` is a caller error and is REFUSED with a :class:`FitError`
    (V4-D2 rider). It used to raise ``ZeroDivisionError`` from the round-robin
    deal, an exception that names an arithmetic accident rather than the
    argument that caused it.
    """
    return folds_by_game_seed([int(ex.game_seed) for ex in examples], k)


def folds_by_game_seed(game_seeds: Sequence[int], k: int) -> list[list[int]]:
    """The grouped-``game_seed`` deal :func:`_seed_folds` performs, over bare seeds.

    Split out so a corpus that is NOT a list of :class:`Example` — the L3
    draft-search rung fits its beam prior from raw label rows — gets the SAME
    folds as every other rung rather than a second, similar-looking split.
    Same determinism (seeds sorted, dealt round-robin) and the same
    degenerate-corpus behaviour.
    """
    if k <= 0:
        raise FitError(
            f"k must be a positive number of folds, got {k}. A non-positive k used "
            f"to reach ``folds[position % n_folds]`` with ``n_folds <= 0`` and die "
            f"with ZeroDivisionError, which reads as a bug in the fit rather than "
            f"as the caller asking for zero folds."
        )
    by_seed: dict[int, list[int]] = {}
    for i, seed in enumerate(game_seeds):
        by_seed.setdefault(int(seed), []).append(i)
    seeds = sorted(by_seed)
    if len(seeds) < 2:
        return []
    n_folds = min(k, len(seeds))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for position, seed in enumerate(seeds):
        folds[position % n_folds].extend(by_seed[seed])
    return [f for f in folds if f]


def _cv_head_metrics(
    examples: Sequence[Example],
    folds: Sequence[Sequence[int]],
    blocks: Sequence[np.ndarray],
    targets: Sequence[int],
    feature_names: Sequence[str],
    *,
    l2: float,
    iters: float | int,
    lr: float,
    seed: int,
) -> tuple[list[dict[str, Any]], float, float]:
    """Held-out NLL / top-1 for ONE head over already-computed grouped folds.

    Head-agnostic on purpose: the road-null comparison and the settlement
    out-of-sample report (V4-D2 rider) must be the same arithmetic on the same
    folds, or "grouped-CV NLL is the selection headline" would mean two
    different quantities depending on which head is being read.

    Returns ``(per_fold_rows, pooled_nll, pooled_agreement)``. Pooling is
    weighted by held-out size, which is what makes the number an estimate of
    the per-pick loss rather than an unweighted mean over folds of unequal size.
    """
    rows: list[dict[str, Any]] = []
    n_total = 0
    nll_total = 0.0
    hits_total = 0.0
    for fold_idx, held_out in enumerate(folds):
        held = set(int(i) for i in held_out)
        train = [i for i in range(len(examples)) if i not in held]
        w, mean, scale = _fit_head(
            [blocks[i] for i in train],
            [targets[i] for i in train],
            l2=l2,
            iters=int(iters),
            lr=lr,
            seed=seed,
        )
        fitted = ScorerWeights(
            feature_names=tuple(feature_names), weights=w, mean=mean, scale=scale
        )
        nll, agree = _nll_and_agreement(
            fitted, [blocks[i] for i in held_out], [targets[i] for i in held_out]
        )
        rows.append(
            {
                "fold": fold_idx,
                "n_train": len(train),
                "n_held_out": len(held_out),
                "game_seeds_held_out": sorted({int(examples[i].game_seed) for i in held_out}),
                "nll": nll,
                "agreement": float(np.mean(agree)),
            }
        )
        n_total += len(held_out)
        nll_total += nll * len(held_out)
        hits_total += float(np.sum(agree))
    return rows, nll_total / max(1, n_total), hits_total / max(1, n_total)


def _grouped_cv_report(
    examples: Sequence[Example],
    blocks: Sequence[np.ndarray],
    targets: Sequence[int],
    feature_names: Sequence[str],
    *,
    l2: float,
    iters: int,
    lr: float,
    seed: int,
    k: int,
    in_sample: dict[str, float],
) -> dict[str, Any]:
    """Out-of-sample grouped-CV report for one head (V4-D2 rider).

    The settlement head shipped with an IN-SAMPLE headline only, which is the
    quantity a feature-selection ladder cannot be run on: every rung on the
    ladder adds columns, and in-sample NLL falls when columns are added
    whether or not they carry signal. ``nll`` here is the selection headline
    the spec names; ``in_sample`` is carried alongside so the optimism gap is
    readable rather than inferred.

    Folds are grouped by ``game_seed`` for the same reason the road-null
    comparison is: the four picks of one board share a layout, and splitting
    them across train and held-out leaks it.
    """
    folds = _seed_folds(examples, k)
    if not folds:
        return {
            "evaluation": "in_sample_only",
            "why": (
                "the corpus has fewer than two distinct game_seeds, so there is no "
                "leakage-free way to hold a board out."
            ),
            "k": 0,
            "folds": [],
            "nll": in_sample["nll"],
            "agreement": in_sample["agreement"],
            "in_sample": dict(in_sample),
        }
    rows, nll, agreement = _cv_head_metrics(
        examples,
        folds,
        blocks,
        targets,
        feature_names,
        l2=l2,
        iters=iters,
        lr=lr,
        seed=seed,
    )
    return {
        "evaluation": "out_of_sample_kfold_grouped_by_game_seed",
        "k": len(folds),
        "folds": rows,
        "nll": nll,
        "agreement": agreement,
        "in_sample": dict(in_sample),
        "optimism_nll": float(nll - in_sample["nll"]),
    }


def _road_null_baseline(
    examples: Sequence[Example],
    road_blocks: Sequence[np.ndarray],
    null_blocks: Sequence[np.ndarray],
    road_targets: Sequence[int],
    in_sample: dict[str, float],
    *,
    l2: float,
    iters: int,
    lr: float,
    seed: int,
    k: int,
) -> dict[str, Any]:
    """Fitted road head vs the one-feature null, held OUT of sample.

    ``beaten_by_fit`` keys on the NLL, which is the quantity both heads are
    fitted to minimise. Top-1 agreement is reported alongside it but does not
    decide: a setup road usually has two or three legal edges, so top-1 moves in
    coarse jumps and a model can win it while being worse calibrated.
    """
    folds = _seed_folds(examples, k)
    if not folds:
        return {
            "feature": ROAD_NULL_FEATURE,
            "evaluation": "in_sample_only",
            "why": (
                "the corpus has fewer than two distinct game_seeds, so there is no "
                "leakage-free way to hold a board out. The comparison below is "
                "IN-SAMPLE and a 3-feature model nesting the 1-feature null can "
                "hardly lose it — read it as a smoke test, not as evidence."
            ),
            "k": 0,
            "folds": [],
            "nll": in_sample["road_nll"],
            "null_nll": in_sample["null_nll"],
            "agreement": in_sample["road_agreement"],
            "null_agreement": in_sample["null_agreement"],
            "beaten_by_fit": in_sample["road_nll"] < in_sample["null_nll"],
            "beaten_by_fit_top1": in_sample["road_agreement"] > in_sample["null_agreement"],
            "in_sample": dict(in_sample),
        }

    road_rows, oos_road_nll, oos_road_agreement = _cv_head_metrics(
        examples,
        folds,
        road_blocks,
        road_targets,
        ROAD_FEATURE_NAMES,
        l2=l2,
        iters=iters,
        lr=lr,
        seed=seed + 1,
    )
    null_rows, oos_null_nll, oos_null_agreement = _cv_head_metrics(
        examples,
        folds,
        null_blocks,
        road_targets,
        (ROAD_NULL_FEATURE,),
        l2=l2,
        iters=iters,
        lr=lr,
        seed=seed + 2,
    )
    reports = [
        {
            "fold": road["fold"],
            "n_train": road["n_train"],
            "n_held_out": road["n_held_out"],
            "game_seeds_held_out": road["game_seeds_held_out"],
            "road_nll": road["nll"],
            "null_nll": null["nll"],
            "road_agreement": road["agreement"],
            "null_agreement": null["agreement"],
        }
        for road, null in zip(road_rows, null_rows, strict=True)
    ]
    return {
        "feature": ROAD_NULL_FEATURE,
        "evaluation": "out_of_sample_kfold_grouped_by_game_seed",
        "k": len(folds),
        "folds": reports,
        "nll": oos_road_nll,
        "null_nll": oos_null_nll,
        "agreement": oos_road_agreement,
        "null_agreement": oos_null_agreement,
        # The NLL is what both heads optimise, so it is what the comparison
        # keys on. Top-1 is reported, never decisive.
        "beaten_by_fit": bool(oos_road_nll < oos_null_nll),
        "beaten_by_fit_top1": bool(oos_road_agreement > oos_null_agreement),
        "in_sample": dict(in_sample),
    }


def _by_position(examples: Sequence[Example], agree: Sequence[bool]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pos in (1, 2, 3, 4):
        idx = [i for i, ex in enumerate(examples) if ex.draft_position == pos]
        out[str(pos)] = {
            "n": len(idx),
            "agreement": (float(np.mean([agree[i] for i in idx])) if idx else None),
        }
    return out


def fit_scorer(
    rows: Iterable[dict[str, Any]],
    *,
    version: str,
    seed: int = 0,
    l2: float = 1e-3,
    iters: int = 1500,
    lr: float = 0.05,
    settlement_feature_subset: Sequence[str] | None = None,
    design: str = SETTLEMENT_DESIGN_V3,
    duplicate_policy: str = "refuse",
    road_null_folds: int = ROAD_NULL_FOLDS,
    settlement_cv_folds: int = SETTLEMENT_CV_FOLDS,
    provenance: dict[str, Any] | None = None,
) -> FitResult:
    """Fit both heads on the non-replay labels in ``rows``.

    Deterministic given ``(rows, seed)`` — the only stochastic element is the
    1e-3 weight init, which is drawn from ``default_rng(seed)``.
    """
    kept = training_rows(rows, duplicate_policy=duplicate_policy)
    if not kept:
        raise FitError("no non-replay label rows to fit on")
    examples = build_examples(
        kept, settlement_feature_subset=settlement_feature_subset, design=design
    )

    design_names, _ = settlement_design(design)
    settle_names = tuple(
        design_names if settlement_feature_subset is None else settlement_feature_subset
    )
    settle_blocks = [ex.settlement_x for ex in examples]
    settle_targets = [ex.settlement_target for ex in examples]
    w, mean, scale = _fit_head(settle_blocks, settle_targets, l2=l2, iters=iters, lr=lr, seed=seed)
    settlement = ScorerWeights(feature_names=settle_names, weights=w, mean=mean, scale=scale)

    road_blocks = [ex.road_x for ex in examples]
    road_targets = [ex.road_target for ex in examples]
    rw, rmean, rscale = _fit_head(
        road_blocks, road_targets, l2=l2, iters=iters, lr=lr, seed=seed + 1
    )
    road = ScorerWeights(feature_names=ROAD_FEATURE_NAMES, weights=rw, mean=rmean, scale=rscale)

    null_blocks = [ex.road_null_x for ex in examples]
    nw, nmean, nscale = _fit_head(
        null_blocks, road_targets, l2=l2, iters=iters, lr=lr, seed=seed + 2
    )
    road_null = ScorerWeights(
        feature_names=(ROAD_NULL_FEATURE,), weights=nw, mean=nmean, scale=nscale
    )

    settle_nll, settle_agree = _nll_and_agreement(settlement, settle_blocks, settle_targets)
    road_nll, road_agree = _nll_and_agreement(road, road_blocks, road_targets)
    null_nll, null_agree = _nll_and_agreement(road_null, null_blocks, road_targets)

    metrics: dict[str, Any] = {
        "n_labels": len(examples),
        "settlement_design": design,
        "duplicate_policy": duplicate_policy,
        "n_settlement_features": len(settle_names),
        "n_road_features": N_ROAD_FEATURES,
        "settlement": {
            "nll": settle_nll,
            "agreement": float(np.mean(settle_agree)),
            "by_position": _by_position(examples, settle_agree),
            "weights": dict(zip(settle_names, [float(x) for x in w], strict=True)),
        },
        "road": {
            "nll": road_nll,
            "agreement": float(np.mean(road_agree)),
            "by_position": _by_position(examples, road_agree),
            "weights": dict(zip(ROAD_FEATURE_NAMES, [float(x) for x in rw], strict=True)),
        },
        # V4-D2 rider: the settlement head gains the same grouped-CV
        # out-of-sample report the road head already had, and THIS number
        # ("settlement_cv" -> "nll") is the feature-selection headline. The
        # in-sample "settlement" -> "nll" above cannot select features: adding
        # columns lowers it whether or not they carry signal.
        "settlement_cv": _grouped_cv_report(
            examples,
            settle_blocks,
            settle_targets,
            settle_names,
            l2=l2,
            iters=iters,
            lr=lr,
            seed=seed,
            k=settlement_cv_folds,
            in_sample={"nll": settle_nll, "agreement": float(np.mean(settle_agree))},
        ),
        "road_null_baseline": _road_null_baseline(
            examples,
            road_blocks,
            null_blocks,
            road_targets,
            {
                "road_nll": road_nll,
                "null_nll": null_nll,
                "road_agreement": float(np.mean(road_agree)),
                "null_agreement": float(np.mean(null_agree)),
            },
            l2=l2,
            iters=iters,
            lr=lr,
            seed=seed,
            k=road_null_folds,
        ),
    }

    scorer = SetupScorer(
        settlement=settlement,
        road=road,
        version=version,
        provenance=dict(provenance or {}) | {"fit_metrics": metrics},
        # The design axis travels with the ARTIFACT, not only with the metrics:
        # ``fit_scorer(..., design='v4')`` is public and would otherwise write a
        # 23-column static artifact stamped only ``feature_version: v3``.
        settlement_design=design,
    )
    return FitResult(scorer=scorer, metrics=metrics)


# ---------------------------------------------------------------------------
# Temperature parity (V4-D1)
# ---------------------------------------------------------------------------
TEMPERATURE_GRID: tuple[float, ...] = (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0)
"""Candidate root softmax temperatures, shared by EVERY rung of the V4-D1
ladder. ``1.0`` is in the grid, so "no temperature" is a value the CV can
choose rather than a case the design excludes.

Lives here rather than in :mod:`catan_rl.setup_phase.pooled_fit` because
V4-D1 binds the treatment to every candidate: "root softmax temperature fit by
grouped CV — and EVERY candidate on the ladder gets the same fitted-temperature
treatment (parity)". A grid that lived with one rung would be one rung's grid.
"""


def _softmax_nll(scored: Sequence[tuple[np.ndarray, int]], temperature: float) -> float:
    """Mean masked-softmax NLL of the labeled candidate at ``temperature``."""
    if temperature <= 0.0:
        raise FitError(f"temperature must be positive, got {temperature}")
    total = 0.0
    for scores, target in scored:
        s = np.asarray(scores, dtype=np.float64) / temperature
        top = float(s.max())
        total += float(-(s[int(target)] - top - np.log(np.exp(s - top).sum())))
    return total / max(1, len(scored))


def fit_temperature(
    scored: Sequence[tuple[np.ndarray, int]],
    *,
    grid: Sequence[float] = TEMPERATURE_GRID,
    protocol: str,
) -> dict[str, Any]:
    """Select a root softmax temperature by minimising NLL over ``grid``.

    ``scored`` is ``(candidate scores, target index)`` per decision point, in
    the RAW units of whichever head produced them — the whole reason the ladder
    needs this is that L3's Charlesworth-yield differences and L1/L2's
    standardised logits live on completely different scales, and the selection
    metric (a paired mean log-probability) is not invariant to that scale.

    ``protocol`` is required and recorded: a temperature fitted on out-of-fold
    scores and one fitted on in-sample scores are different measurements, and a
    report that does not say which it holds cannot be audited. Nothing here
    ever sees the fresh exam picks; the caller passes pre-exam scores only.

    The returned ``boundary`` flag says the argmin sat at an END of the grid —
    a selected boundary means the search wanted to keep going in that
    direction, which is a fact about the fit and not a failure.
    """
    if not scored:
        raise FitError("cannot fit a temperature with zero scored examples")
    values = [float(t) for t in grid]
    if not values:
        raise FitError("the temperature grid is empty")
    report = [{"temperature": t, "nll": _softmax_nll(scored, t)} for t in values]
    best = min(report, key=lambda r: float(r["nll"]))
    chosen = float(best["temperature"])
    return {
        "temperature": chosen,
        "nll": float(best["nll"]),
        "grid": report,
        "protocol": protocol,
        "boundary": chosen in (min(values), max(values)),
        "n_examples": len(scored),
    }


OOF_PROTOCOL: str = "grouped_cv_out_of_fold_on_game_seed"
"""The protocol token the out-of-fold helpers deliver when folds can form."""

IN_SAMPLE_FALLBACK_PROTOCOL: str = "in_sample_fallback_fewer_than_two_game_seeds"
"""The token they deliver when the corpus is too small to hold a board out."""


def oof_protocol_for_seeds(game_seeds: Sequence[int], k: int = SETTLEMENT_CV_FOLDS) -> str:
    """Which protocol :func:`out_of_fold_settlement_scores` /
    :func:`out_of_fold_draft_search_scores` will ACTUALLY deliver on this corpus.

    Both helpers degrade to an in-sample fit when :func:`folds_by_game_seed`
    cannot form a fold, and neither returns a signal a caller could stamp. A
    caller that hardcodes the out-of-fold token would then assert a grouped-CV
    protocol over an in-sample calibration — the exact false protocol claim
    Amendment A1.1 voided the first L3 kill verdict over. So callers derive the
    token from here, off the same fold arithmetic the helpers use, instead of
    writing a literal.
    """
    return OOF_PROTOCOL if folds_by_game_seed(list(game_seeds), k) else IN_SAMPLE_FALLBACK_PROTOCOL


def out_of_fold_settlement_scores(
    examples: Sequence[Example],
    *,
    l2: float = 1e-3,
    iters: int = 1500,
    lr: float = 0.05,
    seed: int = 0,
    k: int = SETTLEMENT_CV_FOLDS,
) -> list[tuple[np.ndarray, int]]:
    """``(scores, target)`` per example, each scored by a head fit WITHOUT it.

    The grouped-``game_seed`` folds :func:`_seed_folds` already defines, so the
    static rung's temperature is selected on exactly the protocol the pooled
    rungs use — held-out NLL under a head that never saw the held-out board.
    Falls back to the in-sample head when the corpus has too few boards to hold
    one out; the caller records which protocol it got, deriving the token from
    :func:`oof_protocol_for_seeds` rather than assuming this one.
    """
    blocks = [ex.settlement_x for ex in examples]
    targets = [ex.settlement_target for ex in examples]
    names = tuple(str(i) for i in range(blocks[0].shape[1])) if blocks else ()
    folds = _seed_folds(examples, k)
    out: list[tuple[np.ndarray, int]] = [(np.zeros(1), 0)] * len(examples)
    if not folds:
        w, mean, scale = _fit_head(blocks, targets, l2=l2, iters=iters, lr=lr, seed=seed)
        head = ScorerWeights(feature_names=names, weights=w, mean=mean, scale=scale)
        return [(head.score(x), t) for x, t in zip(blocks, targets, strict=True)]
    for held_out in folds:
        held = set(held_out)
        train = [i for i in range(len(examples)) if i not in held]
        w, mean, scale = _fit_head(
            [blocks[i] for i in train],
            [targets[i] for i in train],
            l2=l2,
            iters=iters,
            lr=lr,
            seed=seed,
        )
        head = ScorerWeights(feature_names=names, weights=w, mean=mean, scale=scale)
        for i in held_out:
            out[i] = (head.score(blocks[i]), targets[i])
    return out


def out_of_fold_draft_search_scores(
    rows: Sequence[dict[str, Any]],
    *,
    config: DraftSearchConfig,
    l2: float = 1e-3,
    iters: int = 1500,
    lr: float = 0.05,
    seed: int = 0,
    k: int = SETTLEMENT_CV_FOLDS,
    duplicate_policy: str = "refuse",
) -> list[tuple[np.ndarray, int]]:
    """``(root values, target index)`` per row, each searched under a beam prior
    fit WITHOUT that row's ``game_seed`` fold.

    The L3 analogue of :func:`out_of_fold_settlement_scores`, and the reason it
    exists is Amendment A1.1: the first cut fitted L3's root temperature on
    roots produced by a beam prior that had seen every one of those rows, then
    minimised NLL on the same rows — an in-sample calibration compared against
    three rungs calibrated out of fold.

    The ladder's protocols are not literally uniform: L1/L2 select ``T``
    JOINTLY with ``lambda_dev`` on the pooled grouped CV, and L3 has no
    ``lambda_dev``. Its analogue is therefore L0's — ``T`` fitted on out-of-fold
    scores under the same :func:`folds_by_game_seed` grouping, the same
    :data:`TEMPERATURE_GRID`, the same ``k`` — and applied at grade time to a
    beam prior fit on the full corpus.

    ``config`` must be the UNTEMPERED search: the values returned are RAW
    backed-up leaf values, which is what a temperature is then fitted on.
    Cost is NOT multiplied by ``k``: every row is searched exactly once, held
    out of exactly one fold. Falls back to an in-sample prior when the corpus
    has too few distinct boards to hold one out, exactly as the settlement
    analogue does; the caller records which protocol it got, deriving the token
    from :func:`oof_protocol_for_seeds` rather than assuming this one.
    """
    rows = list(rows)
    if not rows:
        raise FitError("cannot score an empty corpus")
    if config.temperature != 1.0:
        raise FitError(
            f"out_of_fold_draft_search_scores expects the UNTEMPERED search "
            f"(temperature 1.0), got {config.temperature}. Dividing here and then "
            f"fitting a temperature on the result fits a correction to a correction."
        )
    folds = folds_by_game_seed([int(r["game_seed"]) for r in rows], k)
    if not folds:
        folds = [list(range(len(rows)))]
        train_for: list[list[int]] = [list(range(len(rows)))]
    else:
        train_for = [[i for i in range(len(rows)) if i not in set(held)] for held in folds]

    out: list[tuple[np.ndarray, int]] = [(np.zeros(1), 0)] * len(rows)
    for held_out, train in zip(folds, train_for, strict=True):
        prior = fit_scorer(
            [rows[i] for i in train],
            version="oof_beam_prior",
            seed=seed,
            l2=l2,
            iters=iters,
            lr=lr,
            design=config.design,
            duplicate_policy=duplicate_policy,
        ).scorer
        for i in held_out:
            row = rows[i]
            gen, _scenario = replay_scenario(row)
            values = root_values(gen, prior.settlement, prior.road, config=config)
            vertices = sorted(values)
            out[i] = (
                np.asarray([values[v] for v in vertices], dtype=np.float64),
                vertices.index(int(row["settlement_vertex"])),
            )
    return out


def tempered(scorer: SetupScorer, temperature: float) -> SetupScorer:
    """``scorer`` with its SETTLEMENT head divided by ``temperature``.

    The same fold the pooled head does internally (``(w + δ_p) / T``), applied
    to a static head so that L0 and L3's beam prior can carry a fitted
    temperature without a second scoring path. The road head is untouched: the
    temperature calibrates the SETTLEMENT choice distribution the exam grades.
    """
    if temperature <= 0.0:
        raise FitError(f"temperature must be positive, got {temperature}")
    settlement = replace(scorer.settlement, weights=scorer.settlement.weights / temperature)
    return replace(scorer, settlement=settlement)


def settlement_grades(
    scorer: SetupScorer,
    rows: Iterable[dict[str, Any]],
    *,
    settlement_feature_subset: Sequence[str] | None = None,
    design: str = SETTLEMENT_DESIGN_V3,
) -> list[PickGrade]:
    """Per-row :class:`~catan_rl.setup_phase.scorer.PickGrade` for a fitted scorer.

    Grading happens in CANDIDATE space (the legal-vertex block the fit itself
    uses), so the distribution is the masked softmax over exactly the vertices
    that were legal at that decision point — the same mask the u500 baseline is
    read under. Only ``top1`` is mapped back to a board vertex index, because it
    is the only field whose value means a vertex rather than a probability.

    REFUSES a draft-search beam prior (``v2d``): its head orders the beam and
    is not the model the exam grades. See
    :meth:`~catan_rl.setup_phase.scorer.SetupScorer.refuse_static_grading`.
    """
    scorer.refuse_static_grading()
    examples = build_examples(
        rows, settlement_feature_subset=settlement_feature_subset, design=design
    )
    out: list[PickGrade] = []
    for ex in examples:
        scores = scorer.settlement.score(ex.settlement_x)
        grade = grade_scores(scores, ex.settlement_target)
        out.append(replace(grade, top1=int(ex.settlement_candidates[grade.top1])))
    return out


def top1_agreement(
    scorer: SetupScorer,
    rows: Iterable[dict[str, Any]],
    *,
    settlement_feature_subset: Sequence[str] | None = None,
    design: str = SETTLEMENT_DESIGN_V3,
) -> list[bool]:
    """Per-row top-1 settlement agreement for an already-fitted scorer.

    Kept as the thin view over :func:`settlement_grades` that the pilot-
    continuity reports read; D4 v2's exam grades distributions, not this.
    """
    return [
        g.agree
        for g in settlement_grades(
            scorer, rows, settlement_feature_subset=settlement_feature_subset, design=design
        )
    ]

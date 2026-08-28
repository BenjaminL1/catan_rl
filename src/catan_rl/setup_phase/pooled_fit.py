"""L1 — the partially-pooled per-position settlement head (V4-D1).

The council's measurement that opened this ladder: refitting the EXISTING v3
features PER DRAFT POSITION, cleanly on the pre-exam rows, moved clear-pick
top-1 from 26/58 to 33/58 out of sample. The owner's opening policy is not one
policy — ``n_new_resources`` runs +0.18 → +1.74 across positions and
``opponent_best_margin`` flips sign at position 4 — and a single pooled weight
vector has to average those into a compromise that is right nowhere.

**Partially pooled, not fully free.** A free per-position fit is four
independent 16-parameter models over ~68 examples each: 4.6 examples per
parameter, which V4-D1 records as underpowered (measured log-prob
non-significant, position 2 outright worse). This module fits ONE shared weight
vector ``w`` plus four small deviations ``δ_p``, under a heavier penalty on the
deviations::

    score_p(x) = ((x - mean) / scale) @ (w + δ_p)
    loss       = masked-softmax NLL + λ‖w‖² + λ_dev Σ_p ‖δ_p‖²,   λ_dev > λ

That is convex in ``(w, δ)`` — the objective is the same masked-softmax NLL the
pooled fit already minimises, composed with a linear reparameterisation, plus a
quadratic — so the existing full-batch Adam loop finds the same optimum from
any start. ``λ_dev`` is the ONE new hyperparameter, and it is selected by
grouped cross-validation on ``game_seed``, never by looking at the exam picks.

**Temperature parity.** A root softmax temperature is fitted here by the same
grouped CV, because L3 (draft-search) needs one and a ladder where only the top
rung is temperature-tuned compares tuning against architecture. Temperature is
folded into the saved weights (``w / T``), so the artifact stays a plain linear
model with no extra runtime knob — the value is recorded in provenance so the
fold is auditable rather than invisible.

**The pos-3/4 degeneracy is resolved by DROPPING a column, explicitly.**
``n_hexes_x_second`` is identically zero at positions 1-2 and byte-identical to
``n_adjacent_hexes`` at positions 3-4 (measured; pinned by
``tests/unit/setup_phase/test_identifiability.py``). Its entire content is the
interaction 'n_adjacent_hexes, but only at positions 3-4', which per-position
weights now carry natively. Leaving it in and letting the penalty "hide" it
would publish an arbitrary split of one weight across two columns as if it were
identified. :data:`DROPPED_FOR_POOLED` names it, and the drop is stamped into
the fit's provenance.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from catan_rl.setup_phase.fit import (
    TEMPERATURE_GRID,
    Example,
    FitError,
    _seed_folds,
    _standardise,
    build_examples,
)
from catan_rl.setup_phase.scorer import (
    PickGrade,
    ScorerOverwriteError,
    ScorerVersionError,
    ScorerWeights,
    SetupScorer,
    grade_scores,
    load_weights,
)
from catan_rl.setup_phase.scorer_features import (
    FEATURE_VERSION,
    SETTLEMENT_DESIGN_V3,
    SETTLEMENT_DESIGNS,
)

POSITIONS: tuple[int, ...] = (1, 2, 3, 4)
"""The snake draft's four decision points. Not configurable: the snake order
``(0, 1, 1, 0)`` is the 1v1 ruleset, and a fifth position would be a different
game."""

DROPPED_FOR_POOLED: tuple[str, ...] = ("n_hexes_x_second",)
"""Columns removed from the per-position design because per-position weights
already express them. See the module docstring; the drop is recorded in
provenance and in the fit report, never done silently."""

LAMBDA_DEVIATION_GRID: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1, 0.3)
"""Candidate ``λ_dev`` values, all strictly above the default ``λ`` of 1e-3.

A grid rather than a fitted hyperparameter because there is exactly one of it
and five grouped-CV fits are cheap; the alternative (an inner optimisation)
would need its own held-out split off a 272-row corpus.

**Do not change this default.** L2's selected ``l2_deviation`` is 0.003, the
grid MINIMUM (``l2_deviation_boundary: true`` in the committed screen), which
normally argues for extending the grid downward. Extending THIS tuple would
make the committed L2 screen and the frozen ``scorer_weights_v2.json``
unreproducible at HEAD and would imply the refreeze Amendment A1 forbids
without owner review. The downward extension therefore ships as a separate,
opt-in SENSITIVITY grid — see :data:`EXTENDED_LAMBDA_DEVIATION_GRID`."""

EXTENDED_LAMBDA_DEVIATION_GRID: tuple[float, ...] = (
    0.001,
    0.002,
    *LAMBDA_DEVIATION_GRID,
)
"""``LAMBDA_DEVIATION_GRID`` extended DOWNWARD, for the boundary sensitivity report.

A selected boundary says the search wanted to keep going in that direction; it
does not say the fit is wrong. This grid answers "how much held-out NLL is on
the other side of the wall" as a REPORT
(``scripts/run_v4_retrospective_screens.py --lambda-dev-sensitivity`` writes
``runs/analysis/v4_lambda_dev_sensitivity.json``), and never as a refit of the
primary. Which grid the shipped artifact was selected on is an owner decision,
because changing it means refreezing.

**It stops at the shared ``λ`` of 1e-3, and that is a HARD floor, not a
choice.** :func:`_fit_partially_pooled` refuses ``λ_dev < λ`` outright: partial
pooling means a per-position deviation is penalised MORE than the shared weight
it deviates from, and below ``λ`` the parameterisation stops being partial
pooling. So the default grid's minimum (0.003) sits only 3x above a structural
wall, and the most this report can ever measure is the two rungs between them.
That bounds how much "the CV wanted to keep going" can be worth."""

# :data:`catan_rl.setup_phase.fit.TEMPERATURE_GRID` is imported above and
# re-exported from this module. It is SHARED with every other rung of the
# ladder — V4-D1 binds the fitted-temperature treatment to all of them — so it
# is defined once, next to the generic :func:`~catan_rl.setup_phase.fit.
# fit_temperature` the static and draft-search rungs use, rather than living
# with the one rung that happened to need it first.


@dataclass(frozen=True)
class PooledScorerWeights:
    """Shared weights plus per-position deviations over one standardisation."""

    feature_names: tuple[str, ...]
    shared: np.ndarray
    deviations: dict[int, np.ndarray]
    mean: np.ndarray
    scale: np.ndarray
    temperature: float = 1.0

    def __post_init__(self) -> None:
        n = len(self.feature_names)
        if np.asarray(self.shared).shape != (n,):
            raise FitError(f"shared weights must have {n} entries")
        missing = [p for p in POSITIONS if p not in self.deviations]
        if missing:
            raise FitError(f"no deviation vector for draft position(s) {missing}")
        if self.temperature <= 0.0:
            raise FitError(f"temperature must be positive, got {self.temperature}")

    def for_position(self, position: int) -> ScorerWeights:
        """The effective linear head at one draft position.

        Returning a plain :class:`ScorerWeights` is the point: every consumer
        downstream — grading, the gate, the artifact writer — keeps working on
        an ordinary linear model, and "per position" is a fact about WHICH head
        is handed over rather than a new scoring path to re-verify.
        """
        if position not in self.deviations:
            raise FitError(f"no weights for draft position {position}")
        effective = (self.shared + self.deviations[position]) / self.temperature
        return ScorerWeights(
            feature_names=self.feature_names,
            weights=effective,
            mean=self.mean,
            scale=self.scale,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "shared": [float(w) for w in self.shared],
            "deviations": {
                str(p): [float(w) for w in self.deviations[p]] for p in sorted(self.deviations)
            },
            "mean": [float(m) for m in self.mean],
            "scale": [float(s) for s in self.scale],
            "temperature": float(self.temperature),
            "by_position": {
                str(p): dict(
                    zip(
                        self.feature_names,
                        [float(w) for w in self.for_position(p).weights],
                        strict=True,
                    )
                )
                for p in POSITIONS
            },
        }


@dataclass
class PooledFitResult:
    weights: PooledScorerWeights
    metrics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def _column_subset(feature_names: Sequence[str]) -> tuple[list[int], tuple[str, ...]]:
    keep = [i for i, n in enumerate(feature_names) if n not in DROPPED_FOR_POOLED]
    return keep, tuple(feature_names[i] for i in keep)


def _fit_partially_pooled(
    blocks: Sequence[np.ndarray],
    targets: Sequence[int],
    positions: Sequence[int],
    *,
    l2: float,
    l2_deviation: float,
    iters: int,
    lr: float,
    seed: int,
) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray, np.ndarray]:
    """Full-batch Adam on the partially-pooled masked-softmax NLL.

    Deterministic given its inputs, exactly like the pooled
    :func:`catan_rl.setup_phase.fit._fit_head` it mirrors — the only stochastic
    element is the 1e-3 weight init from ``default_rng(seed)``.
    """
    if not blocks:
        raise FitError("cannot fit a head with zero examples")
    if l2_deviation < l2:
        raise FitError(
            f"λ_dev ({l2_deviation}) must be at least λ ({l2}): the whole point of "
            f"partial pooling is that a per-position deviation is penalised MORE "
            f"than the shared weight it deviates from."
        )
    mean, scale = _standardise(blocks)
    z = [(b - mean) / scale for b in blocks]
    d = z[0].shape[1]
    index = {p: i for i, p in enumerate(POSITIONS)}
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, 1e-3, size=d * (1 + len(POSITIONS)))

    penalty = np.concatenate([np.full(d, l2), np.full(d * len(POSITIONS), l2_deviation)])
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    n = float(len(z))
    for step in range(1, iters + 1):
        grad = 2.0 * penalty * theta
        for x, target, pos in zip(z, targets, positions, strict=True):
            slot = index.get(int(pos))
            if slot is None:
                raise FitError(f"draft position {pos} is not one of {POSITIONS}")
            lo = d * (1 + slot)
            w = theta[:d] + theta[lo : lo + d]
            logits = x @ w
            logits -= logits.max()
            p = np.exp(logits)
            p /= p.sum()
            g = (x.T @ p - x[target]) / n
            grad[:d] += g
            grad[lo : lo + d] += g
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * grad * grad
        theta = theta - lr * (m / (1.0 - b1**step)) / (np.sqrt(v / (1.0 - b2**step)) + eps)
    deviations = {p: theta[d * (1 + i) : d * (2 + i)].copy() for p, i in index.items()}
    return theta[:d].copy(), deviations, mean, scale


def _nll_and_agreement(
    weights: PooledScorerWeights,
    blocks: Sequence[np.ndarray],
    targets: Sequence[int],
    positions: Sequence[int],
) -> tuple[float, list[bool]]:
    heads = {p: weights.for_position(p) for p in POSITIONS}
    nll = 0.0
    agree: list[bool] = []
    for x, target, pos in zip(blocks, targets, positions, strict=True):
        s = heads[int(pos)].score(x)
        top = s.max()
        nll += float(-(s[target] - top - np.log(np.exp(s - top).sum())))
        agree.append(int(np.argmax(s)) == int(target))
    return nll / max(1, len(blocks)), agree


def _blocks_for(
    examples: Sequence[Example], keep: Sequence[int]
) -> tuple[list[np.ndarray], list[int], list[int]]:
    blocks = [ex.settlement_x[:, list(keep)] for ex in examples]
    targets = [ex.settlement_target for ex in examples]
    positions = [int(ex.draft_position) for ex in examples]
    return blocks, targets, positions


def fit_pooled_settlement(
    examples: Sequence[Example],
    feature_names: Sequence[str],
    *,
    l2: float = 1e-3,
    l2_deviation_grid: Sequence[float] = LAMBDA_DEVIATION_GRID,
    temperature_grid: Sequence[float] = TEMPERATURE_GRID,
    iters: int = 1500,
    lr: float = 0.05,
    seed: int = 0,
    k: int = 5,
) -> PooledFitResult:
    """Fit L1 and report its grouped-CV headline.

    ``λ_dev`` and the root temperature are BOTH selected on the same grouped
    folds — held-out NLL is the criterion, which is the quantity V4-D2 names as
    the ladder's selection headline. Selection never touches the fresh exam
    picks: the caller is expected to have passed pre-exam rows only, and this
    function has no way to reach the others.
    """
    if not examples:
        raise FitError("cannot fit the pooled head with zero examples")
    keep, kept_names = _column_subset(feature_names)
    blocks, targets, positions = _blocks_for(examples, keep)
    folds = _seed_folds(examples, k)

    def _fit(idx: Sequence[int], l2_dev: float) -> PooledScorerWeights:
        shared, devs, mean, scale = _fit_partially_pooled(
            [blocks[i] for i in idx],
            [targets[i] for i in idx],
            [positions[i] for i in idx],
            l2=l2,
            l2_deviation=l2_dev,
            iters=iters,
            lr=lr,
            seed=seed,
        )
        return PooledScorerWeights(
            feature_names=kept_names, shared=shared, deviations=devs, mean=mean, scale=scale
        )

    grid_report: list[dict[str, Any]] = []
    best: tuple[float, float, float] | None = None  # (nll, l2_dev, temperature)
    if folds:
        for l2_dev in l2_deviation_grid:
            fold_heads = []
            for held_out in folds:
                held = set(held_out)
                train = [i for i in range(len(examples)) if i not in held]
                fold_heads.append((_fit(train, l2_dev), list(held_out)))
            for temperature in temperature_grid:
                total = 0.0
                n_total = 0
                for head, held_out in fold_heads:
                    tempered = PooledScorerWeights(
                        feature_names=head.feature_names,
                        shared=head.shared,
                        deviations=head.deviations,
                        mean=head.mean,
                        scale=head.scale,
                        temperature=temperature,
                    )
                    nll, _ = _nll_and_agreement(
                        tempered,
                        [blocks[i] for i in held_out],
                        [targets[i] for i in held_out],
                        [positions[i] for i in held_out],
                    )
                    total += nll * len(held_out)
                    n_total += len(held_out)
                cv_nll = total / max(1, n_total)
                grid_report.append(
                    {"l2_deviation": l2_dev, "temperature": temperature, "cv_nll": cv_nll}
                )
                if best is None or cv_nll < best[0]:
                    best = (cv_nll, l2_dev, temperature)

    cv_nll, l2_dev_chosen, temperature_chosen = (
        best if best is not None else (float("nan"), float(l2_deviation_grid[0]), 1.0)
    )
    final = _fit(list(range(len(examples))), l2_dev_chosen)
    weights = PooledScorerWeights(
        feature_names=final.feature_names,
        shared=final.shared,
        deviations=final.deviations,
        mean=final.mean,
        scale=final.scale,
        temperature=temperature_chosen,
    )
    in_nll, in_agree = _nll_and_agreement(weights, blocks, targets, positions)
    by_position = {
        str(pos): {
            "n": sum(1 for p in positions if p == pos),
            "agreement": (
                float(np.mean([a for a, p in zip(in_agree, positions, strict=True) if p == pos]))
                if any(p == pos for p in positions)
                else None
            ),
        }
        for pos in POSITIONS
    }
    metrics: dict[str, Any] = {
        "candidate": "L1_partially_pooled_per_position",
        "n_labels": len(examples),
        "dropped_columns": list(DROPPED_FOR_POOLED),
        "dropped_because": (
            "n_hexes_x_second is identically zero at positions 1-2 and byte-identical "
            "to n_adjacent_hexes at positions 3-4; per-position weights carry its "
            "entire content natively. Keeping it would publish an arbitrary split of "
            "one weight across two columns as if it were identified."
        ),
        "n_settlement_features": len(kept_names),
        "l2": l2,
        "l2_deviation": l2_dev_chosen,
        "temperature": temperature_chosen,
        "selection": {
            "criterion": "grouped_cv_nll_on_game_seed",
            "k": len(folds),
            "grid": grid_report,
            "cv_nll": cv_nll,
            # A hyperparameter selected at an END of its grid means the CV
            # wanted to keep going in that direction and was stopped by the
            # grid, not by the data. Recorded rather than left for a reader to
            # notice: lambda_dev is the ONE knob that buys back the power
            # partial pooling exists to buy, and a floor selection says the
            # penalty that is supposed to be doing that work is barely engaged.
            "l2_deviation_boundary": bool(
                l2_dev_chosen in (min(l2_deviation_grid), max(l2_deviation_grid))
            ),
            "temperature_boundary": bool(
                temperature_chosen in (min(temperature_grid), max(temperature_grid))
            ),
            "l2_deviation_grid": [float(v) for v in l2_deviation_grid],
            "temperature_grid": [float(v) for v in temperature_grid],
        },
        "settlement": {
            "nll": in_nll,
            "agreement": float(np.mean(in_agree)),
            "by_position": by_position,
            "weights": weights.to_dict()["by_position"],
            "shared_weights": dict(
                zip(kept_names, [float(w) for w in weights.shared], strict=True)
            ),
            # What ``shared_weights`` is NOT: the head any draft position
            # actually scores with. That head is ``(shared + deviation_p) / T``
            # and lives in ``weights`` above, per position. The distinction
            # matters because the per-position SPREAD is the entire L1
            # hypothesis — publishing the shared component alone would average
            # away the thing the rung was built to show.
            "shared_weights_caveat": (
                "shared_weights is the POOLED component w only. No draft "
                "position scores with it: the effective head at position p is "
                "(w + delta_p) / T, published per position under "
                "settlement.weights."
            ),
        },
    }
    return PooledFitResult(weights=weights, metrics=metrics)


def pooled_grades(
    weights: PooledScorerWeights,
    examples: Sequence[Example],
    feature_names: Sequence[str],
) -> list[tuple[int, np.ndarray]]:
    """``(target_index, scores)`` per example under the position-matched head.

    ``feature_names`` names the columns of ``ex.settlement_x`` as built, which
    is the FULL design; the pooled head dropped columns (see
    :data:`DROPPED_FOR_POOLED`), so the subsetting has to happen here rather
    than being assumed of the caller.

    Deliberately returns raw scores rather than ``PickGrade``s: the gate builds
    those itself from candidate-space scores, and duplicating that construction
    here would be a second place for the grading convention to drift.
    """
    names = list(feature_names)
    missing = [n for n in weights.feature_names if n not in names]
    if missing:
        raise FitError(f"the fitted head needs columns absent from the design: {missing}")
    keep = [names.index(n) for n in weights.feature_names]
    heads = {p: weights.for_position(p) for p in POSITIONS}
    return [
        (ex.settlement_target, heads[int(ex.draft_position)].score(ex.settlement_x[:, keep]))
        for ex in examples
    ]


def grade_in_candidate_space(
    candidates: Sequence[int] | np.ndarray, scores: np.ndarray, target: int
) -> PickGrade:
    """:func:`grade_scores`, with ``top1`` mapped back to a board vertex.

    THE one place the top-1 remapping lives on the pooled side. Every path that
    grades a frozen primary goes through it — :func:`pooled_pick_grades` for the
    retrospective screens, :meth:`LoadedArtifact.pick_grades` for the deciding
    exam and the miss viewer — so the two can never come to disagree about which
    vertex the head preferred. A second copy is a second place for the
    convention to drift, and the drift would show up as a changed hit count on
    an exam nobody re-ran.

    Only ``top1`` is mapped, for the same reason
    :func:`catan_rl.setup_phase.fit.settlement_grades` maps only that field: it
    is the only one whose value means a vertex rather than a probability.
    """
    grade = grade_scores(scores, target)
    return replace(grade, top1=int(candidates[grade.top1]))


def pooled_pick_grades(
    weights: PooledScorerWeights,
    examples: Sequence[Example],
    feature_names: Sequence[str],
) -> list[PickGrade]:
    """:class:`PickGrade` per example under the position-matched pooled head.

    The one place a pooled head turns into the gate's currency. It lives here
    rather than in the screen script that first needed it because the DECIDING
    exam has to grade the frozen primary with exactly the arithmetic the
    retrospective screens ranked it by.
    """
    return [
        grade_in_candidate_space(ex.settlement_candidates, scores, target)
        for (target, scores), ex in zip(
            pooled_grades(weights, examples, feature_names), examples, strict=True
        )
    ]


# ---------------------------------------------------------------------------
# Artifact I/O
# ---------------------------------------------------------------------------
POOLED_ARTIFACT_KIND: str = "pooled_per_position"
"""Stamped into every pooled artifact.

A pooled head is NOT a ``SetupScorer``: it holds five weight vectors and picks
one by draft position. Loading it into the static loader would score every
position with whatever vector happened to be first, so the kind is checked on
the way in rather than inferred from the shape."""


def pooled_to_dict(
    weights: PooledScorerWeights,
    *,
    version: str,
    settlement_design: str,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The on-disk payload for a fitted pooled head."""
    return {
        "kind": POOLED_ARTIFACT_KIND,
        "version": version,
        "feature_version": FEATURE_VERSION,
        "settlement_design": settlement_design,
        "settlement": weights.to_dict(),
        "provenance": dict(provenance or {}),
    }


def pooled_from_dict(payload: Mapping[str, Any]) -> PooledScorerWeights:
    """Rebuild a pooled head, REFUSING a payload of the wrong kind or epoch."""
    kind = str(payload.get("kind", ""))
    if kind != POOLED_ARTIFACT_KIND:
        raise ScorerVersionError(
            f"artifact kind {kind!r} is not {POOLED_ARTIFACT_KIND!r}. A pooled head "
            f"picks its weight vector by draft position; loading one through the "
            f"static path would score every position with the same vector."
        )
    version = str(payload.get("feature_version", ""))
    if version != FEATURE_VERSION:
        raise ScorerVersionError(
            f"weights were fitted against feature_version {version!r} but this "
            f"build computes {FEATURE_VERSION!r}. Refit rather than scoring an old "
            f"weight vector against new columns."
        )
    block = payload["settlement"]
    # ``feature_version`` alone does not identify the arithmetic these weights
    # were fitted against: the v4 columns ship as a SECOND NAMED DESIGN under
    # the same ``feature_version``. That dispatch is ratified by AMENDMENT A1.2
    # (2026-08-25), not by V4-D3 — V4-D3 as written required the bump once L2
    # won selection, L2 did win, and the bump was not made. Without this check
    # a payload
    # naming an unknown design, or naming columns that design does not contain,
    # would load silently and be scored against whatever the build computes
    # today — the exact defect the version refusal above exists to prevent.
    design = str(payload.get("settlement_design", ""))
    if design not in SETTLEMENT_DESIGNS:
        raise ScorerVersionError(
            f"artifact names settlement_design {design!r}, which this build does "
            f"not define (known: {sorted(SETTLEMENT_DESIGNS)}). feature_version "
            f"{version!r} does not pin the design, so the columns cannot be checked."
        )
    design_names = set(SETTLEMENT_DESIGNS[design][0])
    unknown = [str(n) for n in block["feature_names"] if str(n) not in design_names]
    if unknown:
        raise ScorerVersionError(
            f"artifact carries columns absent from settlement_design {design!r}: "
            f"{unknown}. The design's arithmetic has changed under a stamp that "
            f"did not; refit rather than scoring these weights."
        )
    return PooledScorerWeights(
        feature_names=tuple(str(n) for n in block["feature_names"]),
        shared=np.asarray(block["shared"], dtype=np.float64),
        deviations={
            int(p): np.asarray(w, dtype=np.float64) for p, w in block["deviations"].items()
        },
        mean=np.asarray(block["mean"], dtype=np.float64),
        scale=np.asarray(block["scale"], dtype=np.float64),
        temperature=float(block.get("temperature", 1.0)),
    )


def _model_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a pooled artifact that ARE the model.

    Provenance is excluded for the same reason it is in the static writer: it
    carries a timestamp and a git sha, so comparing whole files would refuse a
    bit-identical re-run of the same fit — precisely the harmless case.
    """
    settlement = dict(payload.get("settlement") or {})
    settlement.pop("by_position", None)  # derived; not independent state
    return {
        "kind": payload.get("kind"),
        "feature_version": payload.get("feature_version"),
        "settlement_design": payload.get("settlement_design"),
        "settlement": settlement,
    }


def save_pooled_weights(payload: Mapping[str, Any], path: Path, *, overwrite: bool = False) -> None:
    """Write a pooled artifact, REFUSING a same-version content change (D6).

    Same rule and same reasoning as
    :func:`catan_rl.setup_phase.scorer.save_weights`: the artifact version is
    the identity of a fit, and silently changing the weights under a stamp
    retroactively rewrites what every already-graded pick was graded by.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        try:
            existing = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            existing = None
        if (
            isinstance(existing, dict)
            and str(existing.get("version", "")) == str(payload.get("version"))
            and _model_payload(existing) != _model_payload(payload)
        ):
            raise ScorerOverwriteError(
                f"{path} already holds DIFFERENT weights stamped version "
                f"{payload.get('version')!r}. D6 asks for a version bump per refit; "
                f"pass overwrite=True to replace deliberately."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def load_pooled_weights(path: Path) -> tuple[PooledScorerWeights, dict[str, Any]]:
    """``(weights, payload)`` for a pooled artifact on disk."""
    payload = json.loads(Path(path).read_text())
    return pooled_from_dict(payload), payload


STATIC_ARTIFACT_KIND: str = "static"
"""What an artifact with no ``kind`` field is. The static writer predates the
pooled one and stamps no kind, so absence IS the static kind rather than an
error — ``scorer_weights_v1.json`` must keep loading at HEAD (AC4)."""


@dataclass(frozen=True)
class PickDistribution:
    """One row's masked-softmax distribution, in CANDIDATE space.

    ``candidates[i]`` is the board vertex that slot ``i`` scores, and ``target``
    indexes the owner's actual pick — the same convention
    :func:`grade_in_candidate_space` maps ``top1`` back through. Kept as candidate
    space rather than 54-vertex space because that is the space the fit, the
    gate and the u500 baseline all read the mask in; widening it here would
    invent probability mass on illegal vertices.
    """

    candidates: tuple[int, ...]
    scores: np.ndarray
    target: int


@dataclass(frozen=True)
class LoadedArtifact:
    """Either kind of fitted setup artifact, loaded and identified.

    Both frozen artifacts are addressed by the same CLI flags — the labeling
    tool's ``--scorer-weights`` and the exam's ``--scorer VERSION=PATH`` — so
    the tools that Tier 2 runs on need ONE way to open a path and find out what
    they got. Without it a pooled primary is a file no caller can load, which is
    a freeze that delivers nothing.
    """

    kind: str
    version: str
    payload: dict[str, Any]
    static: SetupScorer | None = None
    pooled: PooledScorerWeights | None = None

    @property
    def is_pooled(self) -> bool:
        return self.pooled is not None

    def settlement_design_name(self) -> str:
        """The named design the artifact's columns belong to."""
        return str(self.payload.get("settlement_design", SETTLEMENT_DESIGN_V3))

    def design_columns(self) -> tuple[str, ...]:
        """The FULL design block the fit was built over, in matrix order.

        For a pooled head this is NOT ``pooled.feature_names``: the fit drops
        :data:`DROPPED_FOR_POOLED` and may have dropped columns the
        identifiability suite refused, so the block the grader must BUILD is
        wider than the block it scores with. The freeze script records it in
        provenance for exactly this reason; a payload without it cannot be
        graded and says so rather than guessing.
        """
        recorded = self.payload.get("provenance", {}).get("settlement_design")
        if recorded:
            return tuple(str(c) for c in recorded)
        if self.pooled is not None:
            raise ScorerVersionError(
                f"pooled artifact version {self.version!r} records no "
                f"provenance.settlement_design, so the design matrix its weights "
                f"were fitted against cannot be rebuilt. Refreeze it with "
                f"scripts/freeze_v4_primary.py rather than grading against a "
                f"guessed column list."
            )
        assert self.static is not None
        return tuple(self.static.settlement.feature_names)

    def pick_distributions(self, rows: Sequence[dict[str, Any]]) -> list[PickDistribution]:
        """The raw candidate-space distribution behind each row's grade.

        :meth:`pick_grades` reduces this to the six scalars the gate spends, and
        a reader that wants to SEE why a pick was graded the way it was — which
        vertices the head preferred, and by how much — has nowhere to get that
        from. This is that view, and :meth:`pick_grades` is defined in terms of
        it so the two can never disagree about which head scored which row.
        """
        design = self.settlement_design_name()
        columns = self.design_columns()
        examples = build_examples(rows, settlement_feature_subset=columns, design=design)
        if self.pooled is not None:
            scored = pooled_grades(self.pooled, examples, columns)
        else:
            assert self.static is not None
            self.static.refuse_static_grading()
            scored = [
                (ex.settlement_target, self.static.settlement.score(ex.settlement_x))
                for ex in examples
            ]
        return [
            PickDistribution(
                candidates=tuple(int(v) for v in ex.settlement_candidates),
                scores=scores,
                target=int(target),
            )
            for (target, scores), ex in zip(scored, examples, strict=True)
        ]

    def pick_grades(self, rows: Sequence[dict[str, Any]]) -> list[PickGrade]:
        """Grade label ``rows`` with whichever head this artifact holds.

        This is what makes a frozen primary examinable: ``blind_forward``
        grading hands ONE candidate every pick, and the candidate may be either
        kind.
        """
        return [
            grade_in_candidate_space(dist.candidates, dist.scores, dist.target)
            for dist in self.pick_distributions(rows)
        ]

    def published_weights(self) -> tuple[dict[str, float], str | None]:
        """``(weights, note)`` for the exam report's ``relational_weights``.

        A pooled head has no single weight vector, so what it publishes is the
        SHARED component with a note saying so — the same pairing the
        retrospective screens publish, so the deciding exam's report reads the
        same way as the screen the primary was selected on.

        A STATIC head has exactly one weight vector, so it publishes that,
        unannotated. Returning nothing here made a static primary's exam report
        say ``unpublished_no_source`` while every pick had in fact been graded
        with those very numbers.
        """
        if self.pooled is None:
            assert self.static is not None
            settlement = self.static.settlement
            return (
                {
                    str(name): float(w)
                    for name, w in zip(
                        settlement.feature_names,
                        [float(x) for x in settlement.weights],
                        strict=True,
                    )
                },
                None,
            )
        shared = {
            str(name): float(w)
            for name, w in zip(
                self.pooled.feature_names,
                [float(x) for x in self.pooled.shared],
                strict=True,
            )
        }
        return (
            shared,
            "shared_weights is the POOLED component w. The head that scores "
            "draft position p is (w + delta_p) / T; see "
            "provenance.fit_metrics.settlement.weights for the numbers a "
            "position actually uses.",
        )


def load_artifact(path: Path) -> LoadedArtifact:
    """Load a fitted setup artifact of EITHER kind, identified by its payload.

    Dispatching on the stamped ``kind`` rather than on the shape: a pooled
    payload has no ``road`` block and its settlement block has no
    ``feature_version``, so handing it to the static loader raises a
    ``ScorerVersionError`` naming the wrong problem (an empty feature_version)
    and tells the caller nothing about what it actually opened.
    """
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ScorerVersionError(f"{path} does not hold a scorer artifact object")
    kind = str(payload.get("kind") or STATIC_ARTIFACT_KIND)
    if kind == POOLED_ARTIFACT_KIND:
        return LoadedArtifact(
            kind=kind,
            version=str(payload.get("version", "")),
            payload=payload,
            pooled=pooled_from_dict(payload),
        )
    if kind != STATIC_ARTIFACT_KIND:
        raise ScorerVersionError(
            f"{path} stamps artifact kind {kind!r}, which this build does not "
            f"know how to load (known: {STATIC_ARTIFACT_KIND!r}, "
            f"{POOLED_ARTIFACT_KIND!r})."
        )
    scorer = load_weights(Path(path))
    return LoadedArtifact(kind=kind, version=scorer.version, payload=payload, static=scorer)


__all__ = [
    "DROPPED_FOR_POOLED",
    "EXTENDED_LAMBDA_DEVIATION_GRID",
    "LAMBDA_DEVIATION_GRID",
    "POOLED_ARTIFACT_KIND",
    "POSITIONS",
    "STATIC_ARTIFACT_KIND",
    "TEMPERATURE_GRID",
    "LoadedArtifact",
    "PooledFitResult",
    "PooledScorerWeights",
    "fit_pooled_settlement",
    "grade_in_candidate_space",
    "load_artifact",
    "load_pooled_weights",
    "pooled_from_dict",
    "pooled_grades",
    "pooled_pick_grades",
    "pooled_to_dict",
    "save_pooled_weights",
]

"""V4-D2's identifiability suite: is a new column carrying its own information?

Two collinearity incidents shipped before this module existed and were caught
by hand each time — ``pips_total`` (byte-exactly the row sum of five columns it
sat beside) and ``n_hexes_x_second`` (byte-identical to ``n_adjacent_hexes`` at
draft positions 3-4, identically zero at 1-2). A third, ``grant_hardness``, was
caught in council at ~99% expressible from existing columns. Catching the same
class of defect three times by inspection is what a suite is for.

**Everything here is measured WITHIN EXAMPLE and PER POSITION**, because that
is the only space the fit can see. The model is a masked softmax over the legal
vertices of ONE decision point: a column that is constant across the candidates
of an example contributes the same amount to every logit and cancels in the
softmax entirely. Pooled statistics over all 13k candidate rows therefore say
nothing about identifiability — a column can look richly varying pooled and be
invisible to the likelihood.

The four checks, with the thresholds V4-D2 names:

* **(a) exact collinearity** — :data:`EXACT_COLLINEARITY_TOL`. Kept from the
  v3 work: a column reconstructible from the others to machine precision makes
  every weight in the group arbitrary.
* **(b) near-exact residual** — :data:`NEAR_EXACT_MIN_RESIDUAL`. NEW. A column
  that is 99% explained by its neighbours is not exactly collinear and passes
  (a), which is precisely how ``grant_hardness`` nearly shipped.
* **(c) effective-example floor** — :data:`EFFECTIVE_EXAMPLE_FLOOR`. NEW, and
  the check the two shipped incidents needed: ``n_hexes_x_second`` has ZERO
  within-example variance in every example at positions 1-2, so at those
  positions the fit has no examples to estimate its weight from at all. A
  residual check alone cannot see that, because a column that is constant
  within every example is also uncorrelated with everything.
* **(d) VIF** — computed within-example-centred and per position, and
  **PUBLISHED AS A MEASUREMENT, NEVER BOUND**. The ratified pip block reads
  40-75 structurally (five per-resource pip columns describing one board), so a
  VIF bound would outlaw the design the spec ratified. It is reported with its
  caveat attached, in a ``measurement`` block that no verdict reads.

The suite is vehicle-neutral in the same sense the rest of the scorer package
is: numpy in, dict out, no torch, no engine, no policy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

EXACT_COLLINEARITY_TOL: float = 1e-9
"""(a) Relative residual below which a column is EXACTLY reconstructible from
the others — the v3 probe's threshold, kept unchanged so the ``pips_total``
finding is still reproduced by this suite."""

NEAR_EXACT_MIN_RESIDUAL: float = 0.10
"""(b) The minimum within-example relative residual a NEW column must leave
after being regressed on every other column, at each position it claims.

0.10 means "at least a tenth of this column's within-example variation is its
own". Below that the fitted weight is a split of one direction between two
columns and the published number describes the ridge penalty as much as the
board. The council's ``grant_hardness`` residual of 0.012-0.024 is an order of
magnitude under it; ``grant_wood_and_brick`` at 0.74-0.76 clears it easily."""

EFFECTIVE_EXAMPLE_FLOOR: float = 0.25
"""(c) The minimum fraction of examples in which a NEW column must have NON-ZERO
within-example variance, at each position it claims.

A column constant within an example cancels in that example's softmax, so such
examples contribute nothing to its weight. ``n_hexes_x_second`` scores 0.0 here
at positions 1-2 (identically zero) — the check that would have caught it."""


class IdentifiabilityError(ValueError):
    """Raised when the suite is asked for something it cannot measure."""


def within_example_centred(blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Stack ``blocks`` with each block's own column means subtracted.

    This is the design matrix as the masked softmax sees it: adding a constant
    to every candidate of one decision point changes no probability, so the
    per-example mean is exactly the part of a column the likelihood is blind to.
    """
    if not blocks:
        raise IdentifiabilityError("cannot centre an empty list of example blocks")
    widths = {int(np.asarray(b).shape[1]) for b in blocks}
    if len(widths) != 1:
        raise IdentifiabilityError(f"example blocks disagree on column count: {sorted(widths)}")
    centred = []
    for block in blocks:
        x = np.asarray(block, dtype=np.float64)
        centred.append(x - x.mean(axis=0))
    return np.concatenate(centred, axis=0)


def relative_residual(centred: np.ndarray, col: int) -> float:
    """Fraction of column ``col``'s within-example norm the others cannot explain.

    Least-squares regression of the column on every OTHER column, no intercept
    (the centring already removed it). Returns ``0.0`` for a column with no
    within-example variation at all: nothing is left to explain, and the caller
    is told about that case by :func:`effective_example_fraction` rather than
    by a residual that would misleadingly read as "perfectly collinear".
    """
    x = np.asarray(centred, dtype=np.float64)
    target = x[:, col]
    norm = float(np.linalg.norm(target))
    if norm <= 0.0:
        return 0.0
    others = np.delete(x, col, axis=1)
    if others.shape[1] == 0:
        return 1.0
    coef, *_ = np.linalg.lstsq(others, target, rcond=None)
    resid = target - others @ coef
    return float(np.linalg.norm(resid) / norm)


def effective_example_fraction(blocks: Sequence[np.ndarray], col: int) -> float:
    """Fraction of ``blocks`` in which column ``col`` is not constant.

    "Not constant" is a strict comparison against the block's own range, not an
    epsilon: the shipped failure was an identically-zero column, and a tolerance
    here would only blur the boundary the check exists to draw.
    """
    if not blocks:
        raise IdentifiabilityError("cannot measure an empty list of example blocks")
    varying = 0
    for block in blocks:
        column = np.asarray(block, dtype=np.float64)[:, col]
        if column.size and float(column.max() - column.min()) != 0.0:
            varying += 1
    return varying / len(blocks)


def variance_inflation_factors(centred: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """Within-example-centred VIF per column. A MEASUREMENT, never a bound.

    ``VIF = 1 / (1 - R^2)`` from the same regression :func:`relative_residual`
    runs, so the two numbers are two readings of one fit. Infinite for an
    exactly-collinear column, and ``1.0`` for a column with no within-example
    variation (there is nothing to inflate).
    """
    x = np.asarray(centred, dtype=np.float64)
    if x.shape[1] != len(names):
        raise IdentifiabilityError(f"{x.shape[1]} columns but {len(names)} names")
    out: dict[str, float] = {}
    for j, name in enumerate(names):
        r = relative_residual(x, j)
        if float(np.linalg.norm(x[:, j])) <= 0.0:
            out[name] = 1.0
            continue
        r2 = 1.0 - r * r
        out[name] = float("inf") if r2 >= 1.0 else float(1.0 / (1.0 - r2))
    return out


VIF_CAVEAT: str = (
    "Within-example-centred, per position, and PUBLISHED ONLY. No clause reads "
    "it. The ratified five-column pip block describes one board's dots and "
    "reads 40-75 structurally, so a VIF bound would refuse the design the spec "
    "ratified. Read a high VIF as 'this weight is not cleanly separated from "
    "its neighbours', not as a failure."
)


def _positions_present(positions: Sequence[int]) -> list[int]:
    return sorted({int(p) for p in positions})


def identifiability_report(
    blocks: Sequence[np.ndarray],
    positions: Sequence[int],
    names: Sequence[str],
    *,
    new_columns: Sequence[str] = (),
    claimed_positions: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Run all four checks over a per-example design.

    ``blocks[i]`` is one decision point's ``(n_candidates, n_features)`` block
    and ``positions[i]`` its draft position. ``new_columns`` are the columns
    BOUND by checks (b) and (c) — the existing block is measured and reported
    but never failed, since it is the ratified design. ``claimed_positions``
    names, per new column, the positions where it claims to carry information;
    the default is every position present.

    ``passes`` is the conjunction of (a) over ALL columns and (b)+(c) over the
    new ones, at their claimed positions only.
    """
    if len(blocks) != len(positions):
        raise IdentifiabilityError(f"{len(blocks)} example blocks but {len(positions)} positions")
    names = tuple(str(n) for n in names)
    unknown = [c for c in new_columns if c not in names]
    if unknown:
        raise IdentifiabilityError(f"new_columns not in the design: {unknown}")
    claims = dict(claimed_positions or {})
    all_positions = _positions_present(positions)

    per_position: dict[str, Any] = {}
    for pos in all_positions:
        idx = [i for i, p in enumerate(positions) if int(p) == pos]
        subset = [blocks[i] for i in idx]
        centred = within_example_centred(subset)
        per_position[str(pos)] = {
            "n_examples": len(subset),
            "relative_residual": {
                name: relative_residual(centred, j) for j, name in enumerate(names)
            },
            "effective_example_fraction": {
                name: effective_example_fraction(subset, j) for j, name in enumerate(names)
            },
            "measurement": {
                "vif": variance_inflation_factors(centred, names),
                "caveat": VIF_CAVEAT,
            },
        }

    exact: list[dict[str, Any]] = []
    for pos_key, block in per_position.items():
        for name, resid in block["relative_residual"].items():
            varies = block["effective_example_fraction"][name] > 0.0
            if varies and resid < EXACT_COLLINEARITY_TOL:
                exact.append({"column": name, "position": int(pos_key), "relative_residual": resid})

    columns: dict[str, Any] = {}
    for name in new_columns:
        claimed = _positions_present(claims.get(name, all_positions))
        failures: list[dict[str, Any]] = []
        detail: dict[str, Any] = {}
        for pos in claimed:
            block = per_position.get(str(pos))
            if block is None:
                continue
            resid = float(block["relative_residual"][name])
            frac = float(block["effective_example_fraction"][name])
            ok_resid = resid >= NEAR_EXACT_MIN_RESIDUAL
            ok_frac = frac >= EFFECTIVE_EXAMPLE_FLOOR
            detail[str(pos)] = {
                "relative_residual": resid,
                "effective_example_fraction": frac,
                "near_exact_ok": ok_resid,
                "effective_examples_ok": ok_frac,
            }
            if not ok_resid:
                failures.append({"position": pos, "check": "near_exact_residual", "value": resid})
            if not ok_frac:
                failures.append(
                    {"position": pos, "check": "effective_example_floor", "value": frac}
                )
        columns[name] = {
            "claimed_positions": claimed,
            "by_position": detail,
            "passes": not failures,
            "failures": failures,
        }

    return {
        "thresholds": {
            "exact_collinearity_tol": EXACT_COLLINEARITY_TOL,
            "near_exact_min_residual": NEAR_EXACT_MIN_RESIDUAL,
            "effective_example_floor": EFFECTIVE_EXAMPLE_FLOOR,
        },
        "n_examples": len(blocks),
        "positions": per_position,
        "exact_collinearity": exact,
        "new_columns": columns,
        "passes": bool(not exact and all(c["passes"] for c in columns.values())),
    }


__all__ = [
    "EFFECTIVE_EXAMPLE_FLOOR",
    "EXACT_COLLINEARITY_TOL",
    "NEAR_EXACT_MIN_RESIDUAL",
    "VIF_CAVEAT",
    "IdentifiabilityError",
    "effective_example_fraction",
    "identifiability_report",
    "relative_residual",
    "variance_inflation_factors",
    "within_example_centred",
]

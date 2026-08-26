"""V4-D3 Tier 1: pick ONE primary candidate from the retrospective screens.

The retrospective reports are graded on contaminated data — the rows the v4
features were mined from and the ladder was designed against. That makes them
useless as a verdict and useful for exactly two things, both of which
contamination cannot corrupt:

* **KILL.** Leakage biases toward passing, so a candidate that still loses to
  the baseline on leaked data has been genuinely killed.
* **SELECT.** Ranking candidates all graded under the SAME leakage is a
  comparison in which the bias is common to every arm.

This module does the bookkeeping for both and writes the family decision record
V4-D3 requires: every rung's report listed, one primary named, and the tiebreak
stated rather than left implicit in a sort order.

It deliberately does NOT decide whether the primary is good. That is Tier 2's
job, on a prospective no-reveal session labeled AFTER the primary's artifact is
frozen, and nothing here may be cited as an exam result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SELECTION_METRIC: str = "retrospective_paired_mean_log_probability_vs_u500"
"""What the primary is chosen on: the overall paired log-prob delta against the
u500 baseline, read on the gate subset of the retrospective report.

The same proper scoring rule the D4 exam's primary clause uses, so selection and
certification are not measuring different things. Grouped-CV NLL (V4-D2's
feature-selection headline) governs choices INSIDE a rung — which λ_dev, which
temperature; this governs the choice BETWEEN rungs, where the candidates differ
in design and a fit-side number would not be comparable across them."""

TIEBREAK: str = "fewest_fitted_parameters_then_ladder_order"
"""Stated, not implicit. Ties go to the SIMPLER rung — fewer fitted parameters
— and then to the cheaper rung in ladder order (L1 before L2 before L3).

Recorded because a sort with an unstated tiebreak is a decision nobody made:
the ladder exists to buy improvements cheapest-first, so a rung that ties a
cheaper one has not earned its cost."""


CONTROL_RUNG: int = 0
"""The ladder rung that is the SHIPPED design refit on the same corpus.

Not a candidate to be improved on by the kill rule — V4-D4 pins the kill metric
to u500 and this module does not re-legislate it — but the reference every
other rung has to beat to have improved ANYTHING. A rung that loses to the
control on data that favours it is recorded as such (``beats_control``), so a
reader is not left to derive it from a table of four deltas."""


class SelectionError(ValueError):
    """Raised when a family of candidates cannot be ranked."""


def candidate_score(report: Mapping[str, Any]) -> float:
    """The selection metric read off one retrospective report."""
    overall = report.get("overall", {}).get("paired")
    if overall is None:
        raise SelectionError(
            "the report has no overall paired block; a candidate graded on fewer "
            "than two picks cannot be ranked"
        )
    return float(overall["delta"])


KILL_METRIC: str = "picks_2_4_paired_mean_log_probability_vs_u500"
"""What the kill rule reads, distinct from :data:`SELECTION_METRIC`.

V4-D4 pins the kill bar to "picks-2-4 paired log-prob" and says the metric is
UNCHANGED, so the family decision must apply the quantity the spec names — not
the OVERALL delta that happens to be the selection metric. The two are
different subsets (pick 1 is the position where u500 already matches the owner
~55% and there is nothing to learn), and reading one under the other's name is
the kind of substitution pre-registration exists to prevent even when, as on the
2026-08-24 screens, both agree on sign and order."""


def killed(report: Mapping[str, Any]) -> bool:
    """Whether the retrospective screen KILLS this candidate.

    Killed iff the PICKS-2-4 paired log-prob delta against u500 is not positive
    (V4-D4's metric, read off the gate's own ``kill_bar`` block so the family
    decision and the report cannot compute it differently). On LEAKED data a
    candidate that cannot beat the baseline it was fit to look good against will
    not beat it on clean data either — which is the one direction a contaminated
    screen can be trusted in.
    """
    kill_bar = report.get("kill_bar")
    if not isinstance(kill_bar, Mapping) or "delta_gt_0" not in kill_bar:
        raise SelectionError(
            "the report has no kill_bar.delta_gt_0, so V4-D4's picks-2-4 metric "
            "cannot be read. Re-grade the candidate through evaluate_gate rather "
            "than substituting the overall delta, which is a different subset."
        )
    return not bool(kill_bar["delta_gt_0"])


def rank_candidates(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Rank ``candidates`` best-first under :data:`SELECTION_METRIC`.

    Each entry needs ``name``, ``ladder_rung`` (``0`` for the control, then 1,
    2 or 3), ``n_parameters`` and ``report``. Returns the same entries with
    ``score``, ``killed``, ``delta_vs_control``, ``beats_control`` and ``rank``
    attached — the report is echoed, never rewritten.
    """
    if not candidates:
        raise SelectionError("no candidates to rank")
    rows: list[dict[str, Any]] = []
    for entry in candidates:
        for key in ("name", "ladder_rung", "n_parameters", "report"):
            if key not in entry:
                raise SelectionError(f"candidate entry is missing {key!r}: {entry!r}")
        report = entry["report"]
        # FAIL CLOSED on a MISSING key. Every pre-V4 report predates the field
        # and every pre-V4 report IS gate-eligible, so a default of False would
        # wave through exactly the reports this check exists to refuse (see
        # runs/analysis/d4_exam_v1.json, which has neither the key nor an
        # ``exam`` block).
        if "gate_eligible" not in report:
            raise SelectionError(
                f"candidate {entry['name']!r} carries a report with NO "
                f"gate_eligible field. Reports predating V4-D3 have no such "
                f"field and are all gate-eligible; refusing to guess. Re-grade "
                f"the candidate in exam_mode='retrospective'."
            )
        if report["gate_eligible"]:
            raise SelectionError(
                f"candidate {entry['name']!r} carries a GATE-ELIGIBLE report. "
                f"Selection runs on retrospective screens only (V4-D3); ranking a "
                f"gate-eligible report here would spend the deciding exam on a "
                f"choice the contaminated tier is supposed to make."
            )
        rows.append(dict(entry) | {"score": candidate_score(report), "killed": killed(report)})
    _refuse_incomparable_subsets(rows)
    control = next((r for r in rows if int(r["ladder_rung"]) == CONTROL_RUNG), None)
    for row in rows:
        if control is None or row is control:
            row["delta_vs_control"] = None if control is None else 0.0
            row["beats_control"] = None
            continue
        row["delta_vs_control"] = float(row["score"]) - float(control["score"])
        row["beats_control"] = bool(row["delta_vs_control"] > 0.0)
    rows.sort(key=lambda r: (-r["score"], int(r["n_parameters"]), int(r["ladder_rung"])))
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return rows


def _refuse_incomparable_subsets(rows: Sequence[Mapping[str, Any]]) -> None:
    """Refuse a family whose members were graded over DIFFERENT picks.

    Selection's whole warrant is that every arm carries the SAME leakage, so
    the bias is common and the ranking survives it. ``evaluate_gate`` silently
    narrows ``gate_subset`` to ``no_reveal_only`` whenever one candidate's two
    D3 arms diverge, and the overall delta is then a mean over ~half the picks
    — which would be ranked, unremarked, against three deltas over all of them.
    Benign on the 2026-08-24 screens (all four: ``all_fresh_picks``, n=279) and
    absent as a guard, which is the case this refuses.
    """
    seen: dict[tuple[str, int], list[str]] = {}
    for row in rows:
        report = row["report"]
        key = (str(report.get("gate_subset")), int(report.get("n_gate_picks", -1)))
        seen.setdefault(key, []).append(str(row["name"]))
    if len(seen) > 1:
        detail = ", ".join(
            f"{names} graded on {subset} (n={n})" for (subset, n), names in sorted(seen.items())
        )
        raise SelectionError(
            f"candidates were graded over DIFFERENT pick subsets and cannot be "
            f"ranked against each other: {detail}. A ranking is only common-"
            f"leakage-safe if every arm saw the same picks."
        )


def family_decision(
    candidates: Sequence[Mapping[str, Any]],
    *,
    notes: str = "",
) -> dict[str, Any]:
    """The V4-D3 family decision record.

    Names ONE primary. If every candidate is killed there is no primary and the
    record says so — a family whose best member cannot beat u500 on data that
    favours it has nothing worth certifying, and picking "the least bad" would
    spend a prospective session on a candidate the cheap tier already rejected.
    """
    ranked = rank_candidates(candidates)
    control = next((r for r in ranked if int(r["ladder_rung"]) == CONTROL_RUNG), None)
    survivors = [r for r in ranked if not r["killed"]]
    primary = survivors[0]["name"] if survivors else None
    tie = len(survivors) > 1 and abs(survivors[0]["score"] - survivors[1]["score"]) < 1e-12
    return {
        "spec": "setup-scorer-v4-and-deciding-exam",
        "tier": 1,
        "gate_eligible": False,
        "selection_metric": SELECTION_METRIC,
        "kill_metric": KILL_METRIC,
        "tiebreak": TIEBREAK,
        "tiebreak_applied": tie,
        "criterion_rationale": (
            "Contaminated data spent on the one thing contamination cannot "
            "corrupt. Every candidate is graded under the SAME leakage, so the "
            "bias is common to all arms and the RANKING survives it; the LEVEL "
            "does not, which is why no number in this record is an exam result."
        ),
        "candidates": [
            {
                "name": r["name"],
                "ladder_rung": r["ladder_rung"],
                "n_parameters": r["n_parameters"],
                "score": r["score"],
                "killed": r["killed"],
                "delta_vs_control": r["delta_vs_control"],
                "beats_control": r["beats_control"],
                "rank": r["rank"],
                "report_path": r.get("report_path"),
                # Whether this rung's number was MEASURED this run or read off
                # disk under --reuse-existing, and when the report it came from
                # was written. A decision record that cannot say which of its
                # four rungs were re-measured is not an audit record.
                "source": r.get("source"),
                "report_generated_at": r.get("report_generated_at"),
            }
            for r in ranked
        ],
        "primary": primary,
        "all_killed": primary is None,
        # The kill rule is u500-relative and V4-D4 pins it there. The CONTROL
        # comparison is a separate, additive reading, and it is the one a
        # reader wants first: "did this rung improve on the design already
        # shipped, on data that favours it".
        "control": control["name"] if control is not None else None,
        "primary_beats_control": (
            None
            if primary is None or control is None or primary == control["name"]
            else bool(next(r for r in ranked if r["name"] == primary)["beats_control"])
        ),
        "rungs_worse_than_control": [r["name"] for r in ranked if r["beats_control"] is False],
        "notes": notes,
    }


__all__ = [
    "CONTROL_RUNG",
    "KILL_METRIC",
    "SELECTION_METRIC",
    "TIEBREAK",
    "SelectionError",
    "candidate_score",
    "family_decision",
    "killed",
    "rank_candidates",
]

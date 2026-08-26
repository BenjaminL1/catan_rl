#!/usr/bin/env python
"""D4 v2 — the tie-aware, paired, per-position forward exam: scorer vs u500.

PRIMARY metric: paired mean LOG-PROBABILITY of the owner's pick (a proper
scoring rule). Top-1 agreement is reported alongside but no longer decides —
D0 measured the owner's own top-1 self-agreement at ~35%, a labeler ceiling the
pilot scorer already sits at.

Thin CLI. The arithmetic lives in :func:`catan_rl.setup_phase.gate.evaluate_gate`.

Usage::

    python scripts/eval_scorer_vs_u500.py \\
        --labels data/labels/setup/v1/scenarios.jsonl \\
        --baseline runs/anchors/ptr_v1_u500.pt \\
        --scorer v1=data/setup_phase/scorer_weights_v1.json

Unlike ``scripts/eval_setup_agreement.py`` (which measures a fine-tuned
CHECKPOINT on a shard manifest's held-out seeds), this runs on an arbitrary
LABEL SUBSET: the fresh blind-first picks, selected by their ``reveal_mode``
session. That is what D4 asks for, and it is why the shard-manifest CLI is left
untouched rather than generalised.

``--scorer VERSION=PATH`` may be repeated. Every fresh pick is graded by the
scorer version that was LIVE WHEN IT WAS LABELED (D6); a pick whose stamp has no
matching artifact makes the run fail rather than borrow another scorer.

``--exam-mode blind_forward`` is the V4-D3 DECIDING exam: ONE candidate
artifact — the frozen primary, fitted without these picks — grades every pick,
and ``relational_weights`` is keyed by that artifact's version. It is the mode
that makes a frozen primary examinable, and it accepts EITHER artifact kind, so
a per-position pooled primary (ladder rungs 1-2) is gradeable by the same CLI
as a static one. ``--exam-mode retrospective`` grades identically and then
refuses to pass; because it CANNOT pass, the exit code is 0 whenever the report
is not gate-eligible.

PASS is exactly FOUR clauses, and no others:

1. ``>=150`` fresh picks;
2. D3's ``>=20%`` no-reveal anchoring control satisfied;
3. overall paired log-prob CI lower bound ``> 0``;
4. the ``clear`` strictness bar — scorer top-1 on the picks the owner tagged
   ``clear``, at a point estimate ``>= 0.70`` AND a Wilson lower bound
   ``>= 0.50``, measurable only at ``>= 10`` such picks (below that it reports
   ``unmeasured`` and is never satisfied).

The picks-2-4 paired log-prob delta is the KILL BAR's metric and is NOT a PASS
requirement: at 300 cumulative fresh picks, a delta that has still not gone
positive declares the theory-feature approach dead. Requiring it to PASS as well
would make the gate stricter than the one that was pre-registered.

The exit code follows ``report["passes"]``; the four clauses are itemised as
BOOLEANS under ``report["pass_clauses"]``, and the clear bar's three-valued
reason (``satisfied`` / ``below_bar`` / ``unmeasured``) is reported one level up
as ``report["clear_top1_bar_status"]``.

Eval is pinned to CPU per the repo device policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
# Import the catan_rl that ships WITH this script, not whatever an ambient
# ``.pth`` resolves to. A dev-loop worktree and the main checkout both define
# ``catan_rl``; a measurement run that silently graded through the other tree
# would be unreproducible and undetectable from its own output.
sys.path.insert(0, str(REPO_ROOT / "src"))

from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.corpus import fresh_exam_picks
from catan_rl.setup_phase.gate import (
    EXAM_MODE_BLIND_FORWARD,
    EXAM_MODE_STAMP,
    EXAM_MODES,
    evaluate_gate,
    session_metadata,
)
from catan_rl.setup_phase.pooled_fit import load_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "data" / "labels" / "setup" / "v1" / "scenarios.jsonl",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=REPO_ROOT / "runs" / "anchors" / "ptr_v1_u500.pt",
        help="The u500 champion checkpoint the scorer is paired against.",
    )
    parser.add_argument(
        "--scorer",
        action="append",
        default=[],
        metavar="VERSION=PATH",
        help="A fitted scorer artifact and the version stamp it answers to.",
    )
    parser.add_argument(
        "--exam-mode",
        choices=EXAM_MODES,
        default=EXAM_MODE_STAMP,
        help=(
            "How picks are graded. 'stamp' (default) grades each pick with the "
            "scorer version live when it was labeled (D6). 'blind_forward' "
            "grades EVERY pick with ONE candidate artifact fitted WITHOUT them "
            "- the V4-D3 deciding exam's mode, and the only way to grade a "
            "frozen primary. 'retrospective' grades identically and then "
            "refuses to pass."
        ),
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-fresh-picks", type=int, default=150)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not args.scorer:
        parser.error("at least one --scorer VERSION=PATH is required")
    specs: list[tuple[str, Path]] = []
    for spec in args.scorer:
        if "=" not in spec:
            parser.error(f"--scorer must be VERSION=PATH, got {spec!r}")
        version, path = spec.split("=", 1)
        specs.append((version, Path(path)))

    rows = load_scenarios(args.labels)
    meta = session_metadata(args.labels.parent)
    extra: dict[str, Any] = {}
    if args.exam_mode == EXAM_MODE_STAMP:
        # Every pick graded by the version live at label time; a stamp with no
        # matching artifact is an error inside the gate, not a fallback.
        loaded = {v: load_artifact(p) for v, p in specs}
        pooled = sorted(v for v, a in loaded.items() if a.is_pooled)
        if pooled:
            # A pooled head has no single weight vector to hand the stamp path,
            # and stamp mode is the historical D6 grading of ALREADY-labeled
            # picks - none of which were labeled against a pooled artifact.
            parser.error(
                f"--scorer {pooled} name per-position POOLED artifacts, which "
                f"stamp mode cannot grade. Grade a frozen primary with "
                f"--exam-mode {EXAM_MODE_BLIND_FORWARD}."
            )
        extra = {
            "scorers_by_version": {v: a.static for v, a in loaded.items() if a.static is not None}
        }
    else:
        # ONE candidate over ALL the picks (V4-D3). Two candidates here would
        # be two shots at the same alpha, which the spec forbids by name.
        if len(specs) != 1:
            parser.error(
                f"--exam-mode {args.exam_mode} grades exactly ONE candidate "
                f"artifact over every pick; got {len(specs)}. V4-D3 spends the "
                f"deciding exam on the single selected primary at full alpha."
            )
        version, path = specs[0]
        artifact = load_artifact(path)
        picks = fresh_exam_picks(rows, meta)
        weights, note = artifact.published_weights()
        extra = {
            "scorers_by_version": {},
            "candidate_version": version,
            # Grades are handed in rather than the artifact: the candidate may
            # be a pooled head, which scores through its own per-position path.
            "candidate_grades": artifact.pick_grades(picks),
            # NOT ``weights or None``: an empty dict from a design that carries
            # no whitelisted relational column must still say a source WAS
            # published, so the report reads ``source_present_but_no_whitelisted_column``
            # rather than the flatly wrong ``unpublished_no_source``.
            "candidate_weights": weights,
            "candidate_weights_note": note,
            "settlement_design": artifact.settlement_design_name(),
        }

    report = evaluate_gate(
        rows,
        baseline_ckpt=args.baseline,
        session_meta=meta,
        alpha=args.alpha,
        min_fresh_picks=args.min_fresh_picks,
        device="cpu",
        exam_mode=args.exam_mode,
        **extra,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    # A report that CANNOT pass is not a failing exam. ``retrospective`` forces
    # ``passes`` false by construction (V4-D3), so keying the exit code on it
    # would report every screen as a NO-GO; the run succeeded and produced the
    # ranking it exists to produce.
    if not report["gate_eligible"]:
        return 0
    return 0 if report["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

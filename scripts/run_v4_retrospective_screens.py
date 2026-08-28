#!/usr/bin/env python
"""V4-D3 Tier 1 — run the retrospective screens and write the family decision.

Fits every ladder rung on the PRE-EXAM rows alone and grades all of them on the
fresh D4 exam picks in ``exam_mode="retrospective"``. Nothing this script writes
is an exam result: every report carries ``gate_eligible: false`` and
``passes: false`` by construction, and their one power is to KILL a candidate
and to SELECT the single primary (V4-D3).

Usage (labels and the u500 checkpoint live OUTSIDE a dev-loop worktree, which is
why both are explicit paths)::

    python scripts/run_v4_retrospective_screens.py \\
        --labels  $REPO/data/labels/setup/v1/scenarios.jsonl \\
        --baseline $REPO/runs/anchors/ptr_v1_u500.pt \\
        --out-dir runs/analysis

The u500 baseline grades are IDENTICAL across candidates — same picks, same
mask, same checkpoint — so they are computed once and injected into every
screen. Three checkpoint passes for one number would be three chances to
disagree with itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
# Import the catan_rl that ships WITH this script, not whatever an ambient
# ``.pth`` resolves to. A dev-loop worktree and the main checkout both define
# ``catan_rl``; a measurement run that silently graded through the other tree
# would be unreproducible and undetectable from its own output.
sys.path.insert(0, str(REPO_ROOT / "src"))

from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.corpus import fresh_exam_picks, pre_exam_rows, session_metadata
from catan_rl.setup_phase.draft_search import DraftSearchConfig, root_scores
from catan_rl.setup_phase.fit import (
    build_examples,
    fit_scorer,
    fit_temperature,
    oof_protocol_for_seeds,
    out_of_fold_draft_search_scores,
    out_of_fold_settlement_scores,
    replay_scenario,
    tempered,
    training_rows,
)
from catan_rl.setup_phase.gate import EXAM_MODE_RETROSPECTIVE, evaluate_gate
from catan_rl.setup_phase.identifiability import identifiability_report
from catan_rl.setup_phase.pooled_fit import (
    EXTENDED_LAMBDA_DEVIATION_GRID,
    LAMBDA_DEVIATION_GRID,
    POSITIONS,
    fit_pooled_settlement,
    pooled_pick_grades,
)
from catan_rl.setup_phase.scorer import PickGrade, grade_scores
from catan_rl.setup_phase.scorer_features import (
    SETTLEMENT_DESIGN_V3,
    SETTLEMENT_DESIGN_V4,
    SETTLEMENT_FEATURE_NAMES,
    V4_EXTRA_FEATURE_NAMES,
    V4_SETTLEMENT_FEATURE_NAMES,
)
from catan_rl.setup_phase.selection import family_decision

CLAIMED_POSITIONS: dict[str, tuple[int, ...]] = {
    # Both columns read the ACTING seat's own prior settlements, and the snake
    # order (0, 1, 1, 0) gives that seat none until position 3 — seat 1's first
    # pick IS position 2. Claiming positions 1-2 for them would be claiming
    # information that cannot exist there, and the effective-example floor
    # would (correctly) refuse it.
    "adjacent_to_own_prior": (3, 4),
    "grant_hardness": (3, 4),
}

BINDING_COLUMNS: tuple[str, ...] = ("grant_hardness",)
"""Which NEW columns the identifiability suite may DROP — ALL checks, (a)
included.

V4-D1 binds exactly one: ``grant_hardness`` ships "only if it survives V4-D2's
identifiability suite". The other six are ratified BY NAME, so their readings
are PUBLISHED with caveats rather than acted on — the same treatment V4-D2
gives VIF, and for the same reason: a check that can veto a ratified design is
a check re-litigating the spec.

**Check (a) is published, not binding, for a ratified column.** An earlier cut
of this script exempted only (b)/(c) and let exact collinearity drop anything,
which dropped ``engine_pips_after`` — a column V4-D1 names explicitly ("a RAW
BILINEAR term (``new_coverage_pips_builders x engine_pips_after``) with BOTH
main effects present"). That was a departure from a ratified design decision,
and it was also ARBITRARILY ASYMMETRIC: the same suite reads ``pips_wheat``,
``pips_ore``, ``pips_sheep``, ``n_distinct_resources``, ``n_new_resources``,
``n_adjacent_hexes`` and ``opponent_new_resources`` as exactly collinear at one
position or another, and every one of those is KEPT because it is ratified v3.
A rule that keeps seven ratified exact-collinear columns and drops the eighth
is not a rule.

What the exact-collinearity reading DOES buy is a published caveat, which
:data:`RATIFIED_EXACT_COLLINEARITY_CAVEAT` carries into the report and the
roadmap: within a ratified collinear group, the per-column split of one
direction is set by the ridge penalty, so an individual published weight is not
separately identified. That is a statement about what the number means, not a
licence to change the design."""

RATIFIED_EXACT_COLLINEARITY_CAVEAT: str = (
    "Exact collinearity among RATIFIED columns is PUBLISHED, never acted on "
    "(V4-D1 names these columns; V4-D2's check (a) is a probe). Within an "
    "exactly-collinear group the fit sees ONE direction, and the per-column "
    "split of its weight is set by the L2 penalty rather than by the board: "
    "read those individual weights as a group, not as 'ore is worth w'. "
    "engine_pips_after is uncapped and additive in the candidate's own pips, "
    "so within one decision point it equals pips_wheat + pips_ore + "
    "pips_sheep plus an example constant — a conditional logit cannot carry "
    "an alternative-invariant main effect at all, which is the general form of "
    "the same fact. The BILINEAR term the main effect exists to support is "
    "separately identified (residual 0.23-0.54) and is unaffected. "
    "It is NOT a no-op on the FIT either: four L2-penalised standardised "
    "columns spanning ONE direction reach a given effect at a smaller total "
    "penalty than one column would, so carrying engine_pips_after materially "
    "WEAKENS the shrinkage on the wheat/ore/sheep direction. That is a "
    "consequence for what was fitted, not only for how a published weight "
    "reads."
)

LADDER_CANDIDATES: tuple[str, ...] = (
    "L0_v3_pooled",
    "L1_per_position_v3",
    "L2_v4_features",
    "L3_draft_search",
)
"""Every rung V4-D1 defines. The family decision is refused unless all four are
present in the run: ``--skip`` returns before ``screen()`` and so never appends
to ``written``, which would silently select a primary out of a partial field."""

DUPLICATE_POLICY = "first-labeled"
"""The recorded choice the pre-exam corpus needs: the owner ran a free replay
before ``replay_of`` existed, so 20 positions are duplicated with no link to say
so. On the **2026-08-21, 292-row** corpus V4-D2 was read on, 292 rows minus that
dedup WAS the 272 effective examples it names; both counts are that dated
snapshot's. The live store has since grown to 615 rows (2026-08-27) and neither
number describes it."""


SCREEN_SOURCE_MEASURED = "measured"
SCREEN_SOURCE_REUSED = "reused"
SCREEN_SOURCE_REUSED_UNSTAMPED = "reused_unstamped"

VALIDATED_PROVENANCE_KEYS: tuple[str, ...] = (
    "labels_sha256",
    "session_manifests_sha256",
    "baseline",
    "iters",
    "beam_width",
)
"""Which recorded provenance keys a REUSE must match.

``labels_sha256`` is the authoritative identity of the corpus ROWS;
``labels_path`` is informational, so the same store reached through a different
absolute path (a worktree vs the main checkout) must not spuriously refuse.
``git_sha`` and ``generated_at`` are recorded and NOT compared:
``--reuse-existing`` exists to carry an expensive rung across a code change to
a cheap one, so refusing on a different HEAD would refuse every use of the flag
it was added for.

``session_manifests_sha256`` is here because the row hash is NOT the whole
identity of a screen's inputs. Every rung is scored over
:func:`~catan_rl.setup_phase.corpus.fresh_exam_picks`, which resolves each row's
reveal arm and live scorer version by joining on ``session_id`` through
:func:`~catan_rl.setup_phase.corpus.session_metadata` — i.e. out of
``sessions/*/manifest.json``. Editing a manifest's ``reveal_mode`` or
``scorer_version`` therefore moves rows in and out of the exam population
without changing one byte of ``scenarios.jsonl``, and a reuse validated on the
corpus hash alone would rank a number measured over a DIFFERENT population.

**The reason above is the reason.** An earlier framing said this hash was
needed because "the tool adds rows"; that is wrong twice over — added rows
already change ``labels_sha256``, and no tool in this slice writes any. It is
recorded here so the next reader does not inherit the wrong justification."""


class ScreenReuseError(RuntimeError):
    """A reused report was measured under inputs the current run does not share."""


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _session_manifests_sha256(data_dir: Path) -> str:
    """Identity of the session manifests the exam population is resolved from.

    Hashes each ``sessions/<id>/manifest.json`` in sorted order, folding in the
    session directory NAME rather than the absolute path — the same reason
    ``labels_path`` is not validated: a worktree must not refuse a reuse merely
    for reaching the same store from elsewhere. A data dir with no ``sessions``
    directory hashes to the digest of the empty string, which is well defined
    and compares equal to another such dir.
    """
    digest = hashlib.sha256()
    for manifest in sorted(Path(data_dir).glob("sessions/*/manifest.json")):
        digest.update(manifest.parent.name.encode())
        digest.update(b"\0")
        digest.update(manifest.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def screen_provenance(
    *,
    labels_path: Path,
    labels_sha256: str,
    session_manifests_sha256: str,
    baseline: Path,
    iters: int,
    git_sha: str,
    beam_width: int | None = None,
) -> dict[str, Any]:
    """The inputs a written screen was measured under.

    ``beam_width`` belongs to the L3 rung ALONE — it changes only that rung's
    numbers, and recording it on L0-L2 would manufacture false refusals the
    first time the beam is retuned.
    """
    stamp: dict[str, Any] = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "labels_path": str(labels_path),
        "labels_sha256": labels_sha256,
        "session_manifests_sha256": session_manifests_sha256,
        "baseline": str(baseline),
        "iters": int(iters),
        "git_sha": git_sha,
    }
    if beam_width is not None:
        stamp["beam_width"] = int(beam_width)
    return stamp


def reuse_source(
    name: str, report: Mapping[str, Any], current: Mapping[str, Any]
) -> tuple[str, str | None]:
    """``(source, report_generated_at)`` for a report loaded off disk.

    A report written before provenance existed carries no stamp: it is reused
    as ``reused_unstamped`` and never refused, because there is nothing to
    check it against. A STAMPED report is validated key by key over exactly the
    keys it recorded, and a mismatch refuses by name rather than silently
    ranking a number measured on a different corpus.
    """
    recorded = report.get("provenance")
    if not isinstance(recorded, dict):
        return (SCREEN_SOURCE_REUSED_UNSTAMPED, None)
    for key in VALIDATED_PROVENANCE_KEYS:
        if key not in recorded or key not in current:
            continue
        if recorded[key] != current[key]:
            raise ScreenReuseError(
                f"refusing to reuse {name}: it was measured with {key}="
                f"{recorded[key]!r}, but this run has {key}={current[key]!r}. "
                f"Re-measure the rung (drop --reuse-existing) rather than "
                f"ranking a number produced from different inputs."
            )
    generated_at = recorded.get("generated_at")
    return (SCREEN_SOURCE_REUSED, None if generated_at is None else str(generated_at))


def screen_entry(
    name: str,
    rung: int,
    n_parameters: int,
    *,
    path: Path,
    reuse: bool,
    provenance: Mapping[str, Any],
    measure: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """One ladder entry, either loaded off disk or MEASURED.

    ``measure`` is a zero-argument callable and is never called on the reuse
    path. That is what makes ``--reuse-existing`` genuinely skip L3's
    ~47-minute pass instead of paying for it and discarding the answer, and it
    is pinned by a test that hands in a ``measure`` which raises.
    """
    if reuse and path.is_file():
        report = json.loads(path.read_text())
        source, generated_at = reuse_source(name, report, provenance)
        print(f"[screens] {name}: REUSED ({source}) {path}")
    else:
        report = measure()
        source = SCREEN_SOURCE_MEASURED
        generated_at = str(provenance["generated_at"])
    return {
        "name": name,
        "ladder_rung": rung,
        "n_parameters": n_parameters,
        "report": report,
        "report_path": str(path),
        "source": source,
        "report_generated_at": generated_at,
    }


def _draft_search_grades(rows: Any, settlement: Any, road: Any, config: Any) -> list[PickGrade]:
    out: list[PickGrade] = []
    for row in rows:
        gen, scenario = replay_scenario(row)
        scores = root_scores(gen, settlement, road, config=config)
        legal = np.asarray(scenario.legal_settlement_corners, dtype=bool)
        out.append(grade_scores(scores, int(row["settlement_vertex"]), legal=legal))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "data" / "labels" / "setup" / "v1" / "scenarios.jsonl",
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "analysis")
    parser.add_argument("--iters", type=int, default=1500)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help=(
            "Load an already-written v4_retro_<name>.json instead of recomputing "
            "it. Precisely what a reused rung skips: its GRADING pass, and — for "
            "L3 — the out-of-fold temperature fit, which together are the "
            "~47-minute cost the flag exists to avoid. The L0/L1/L2 head fits "
            "run regardless, since later rungs are built from them. A reused "
            "report that carries a provenance stamp is validated against this "
            "run's inputs and REFUSED on a mismatch; one written before the "
            "stamp existed is reused as 'reused_unstamped' and never refused."
        ),
    )
    parser.add_argument(
        "--skip",
        nargs="*",
        default=(),
        help=(
            "Candidate names to skip (the L3 pass takes tens of minutes). A "
            "skipped candidate is NOT in the family decision, so the decision "
            "file is refused rather than rebuilt from a partial ladder — use "
            "--reuse-existing to keep an expensive rung without dropping it."
        ),
    )
    parser.add_argument(
        "--lambda-dev-sensitivity",
        action="store_true",
        help=(
            "Also refit L2 over EXTENDED_LAMBDA_DEVIATION_GRID and write "
            "v4_lambda_dev_sensitivity.json. A REPORT only: the primary is "
            "still selected on the default grid, and nothing is refrozen."
        ),
    )
    args = parser.parse_args()

    rows = load_scenarios(args.labels)
    meta = session_metadata(args.labels.parent)
    pre = training_rows(pre_exam_rows(rows, meta), duplicate_policy=DUPLICATE_POLICY)
    fresh = fresh_exam_picks(rows, meta)
    print(f"[screens] {len(rows)} rows -> {len(pre)} pre-exam fit rows, {len(fresh)} fresh picks")

    from catan_rl.bc.finetune import setup_pick_grades

    baseline = list(setup_pick_grades(Path(args.baseline), fresh, device="cpu"))
    print(f"[screens] u500 baseline graded once over {len(baseline)} picks")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    labels_sha256 = _sha256(args.labels)
    session_manifests_sha256 = _session_manifests_sha256(args.labels.parent)
    git_sha = _git_sha()

    def screen(
        name: str,
        rung: int,
        n_parameters: int,
        grades: Any,
        weights: dict[str, float] | None,
        extra: Any,
        *,
        design_label: str,
        weights_note: Any = None,
    ) -> None:
        path = args.out_dir / f"v4_retro_{name}.json"
        provenance = screen_provenance(
            labels_path=args.labels,
            labels_sha256=labels_sha256,
            session_manifests_sha256=session_manifests_sha256,
            baseline=args.baseline,
            iters=args.iters,
            git_sha=git_sha,
            beam_width=args.beam_width if name == "L3_draft_search" else None,
        )

        def measure() -> dict[str, Any]:
            # Everything expensive lives INSIDE ``measure``: ``extra`` and
            # ``weights_note`` may embed a number that costs tens of minutes to
            # produce (L3's fitted temperature), so they are resolved here
            # rather than at the call site, exactly as ``grades`` already was.
            resolved_extra = extra() if callable(extra) else extra
            resolved_note = weights_note() if callable(weights_note) else weights_note
            report = evaluate_gate(
                rows,
                scorers_by_version={},
                baseline_grades=baseline,
                session_meta=meta,
                min_fresh_picks=1,
                exam_mode=EXAM_MODE_RETROSPECTIVE,
                candidate_version=name,
                candidate_grades=list(grades() if callable(grades) else grades),
                candidate_weights=weights,
                candidate_weights_note=resolved_note,
                # The design the CANDIDATE was graded under. Defaulting it left
                # every screen reporting ``v3`` in ``exam.settlement_design``,
                # including the v4 rung — a straight falsehood in the committed
                # audit record the primary is selected from.
                settlement_design=design_label,
            )
            report["candidate"] = {
                "name": name,
                "ladder_rung": rung,
                "n_parameters": n_parameters,
            }
            report["fit"] = resolved_extra
            # The machine-readable trace a later --reuse-existing validates
            # against: without it a reused report is a number with no record of
            # the inputs that produced it.
            report["provenance"] = dict(provenance)
            path.write_text(json.dumps(report, indent=2, sort_keys=True, default=float))
            print(
                f"[screens] {name}: delta={report['overall']['paired']['delta']:+.4f} "
                f"gate_eligible={report['gate_eligible']} -> {path}"
            )
            return report

        written.append(
            screen_entry(
                name,
                rung,
                n_parameters,
                path=path,
                reuse=bool(args.reuse_existing),
                provenance=provenance,
                measure=measure,
            )
        )

    # ---- L0 control: the shipped v3 design, pooled, refit on pre-exam --------
    v3 = fit_scorer(
        pre,
        version="L0_v3_pooled",
        iters=args.iters,
        duplicate_policy=DUPLICATE_POLICY,
        design=SETTLEMENT_DESIGN_V3,
    )
    # TEMPERATURE PARITY (V4-D1): the static rung gets the same fitted-
    # temperature treatment as the pooled ones. Fitted on OUT-OF-FOLD pre-exam
    # scores under the same grouped-``game_seed`` folds the pooled CV uses, so
    # "L0 with a temperature" is not L0 reading its own training set.
    pre_examples_l0 = build_examples(pre, design=SETTLEMENT_DESIGN_V3)
    l0_temperature = fit_temperature(
        out_of_fold_settlement_scores(pre_examples_l0, iters=args.iters),
        protocol=oof_protocol_for_seeds([int(ex.game_seed) for ex in pre_examples_l0]),
    )
    print(
        f"[screens] L0 temperature = {l0_temperature['temperature']} "
        f"(held-out nll {l0_temperature['nll']:.4f})"
    )
    v3_tempered = tempered(v3.scorer, l0_temperature["temperature"])
    if "L0_v3_pooled" not in args.skip:
        from catan_rl.setup_phase.fit import settlement_grades

        screen(
            "L0_v3_pooled",
            0,
            len(SETTLEMENT_FEATURE_NAMES),
            list(settlement_grades(v3_tempered, fresh)),
            dict(v3.metrics["settlement"]["weights"]),
            {
                "settlement_cv_nll": v3.metrics["settlement_cv"]["nll"],
                "temperature": l0_temperature["temperature"],
                "temperature_fit": l0_temperature,
                "settlement_design_name": SETTLEMENT_DESIGN_V3,
                "settlement_design": list(SETTLEMENT_FEATURE_NAMES),
            },
            design_label=SETTLEMENT_DESIGN_V3,
            weights_note=(
                "Untempered weights as fitted; the graded head is these divided "
                f"by the fitted temperature {l0_temperature['temperature']}."
            ),
        )

    # ---- L1: partially-pooled per-position over the v3 design ---------------
    pre_examples_v3 = pre_examples_l0
    fresh_examples_v3 = build_examples(fresh, design=SETTLEMENT_DESIGN_V3)
    l1 = fit_pooled_settlement(pre_examples_v3, SETTLEMENT_FEATURE_NAMES, iters=args.iters)
    if "L1_per_position_v3" not in args.skip:
        screen(
            "L1_per_position_v3",
            1,
            len(l1.weights.feature_names) * (1 + len(POSITIONS)),
            pooled_pick_grades(l1.weights, fresh_examples_v3, SETTLEMENT_FEATURE_NAMES),
            {k: float(v) for k, v in l1.metrics["settlement"]["shared_weights"].items()},
            {
                "grouped_cv_nll": l1.metrics["selection"]["cv_nll"],
                "l2_deviation": l1.metrics["l2_deviation"],
                "temperature": l1.metrics["temperature"],
                "temperature_protocol": "grouped_cv_on_game_seed_joint_with_lambda_dev",
                "dropped_columns": l1.metrics["dropped_columns"],
                "selection": l1.metrics["selection"],
                "relational_weights_by_position": l1.metrics["settlement"]["weights"],
                # The pooled rungs need this recorded for EVERY rung, not just
                # the one that happened to win: the freeze step reads it to
                # know which columns the frozen artifact should carry.
                "settlement_design_name": SETTLEMENT_DESIGN_V3,
                "settlement_design": list(SETTLEMENT_FEATURE_NAMES),
            },
            design_label=SETTLEMENT_DESIGN_V3,
            weights_note=(
                "shared_weights is the POOLED component w. The head that "
                "scores draft position p is (w + delta_p) / T; see "
                "fit.relational_weights_by_position for the numbers a position "
                "actually uses."
            ),
        )

    # ---- L2: the same parameterisation over the v4 design -------------------
    pre_examples_v4 = build_examples(pre, design=SETTLEMENT_DESIGN_V4)
    fresh_examples_v4 = build_examples(fresh, design=SETTLEMENT_DESIGN_V4)
    ident = identifiability_report(
        [ex.settlement_x for ex in pre_examples_v4],
        [ex.draft_position for ex in pre_examples_v4],
        V4_SETTLEMENT_FEATURE_NAMES,
        new_columns=V4_EXTRA_FEATURE_NAMES,
        claimed_positions=CLAIMED_POSITIONS,
    )
    ident["binding_columns"] = list(BINDING_COLUMNS)
    ident["claimed_positions"] = {k: list(v) for k, v in CLAIMED_POSITIONS.items()}
    exact_columns = {str(e["column"]) for e in ident["exact_collinearity"]}
    dropped_reasons: dict[str, str] = {}
    survivors: list[str] = []
    for name in V4_EXTRA_FEATURE_NAMES:
        # Only a column V4-D1 left conditional may be dropped by ANY check.
        # See BINDING_COLUMNS: the ratified columns' readings are published.
        if name not in BINDING_COLUMNS:
            survivors.append(name)
        elif name in exact_columns:
            dropped_reasons[name] = "exact_collinearity"
        elif not ident["new_columns"][name]["passes"]:
            dropped_reasons[name] = "failed_binding_check"
        else:
            survivors.append(name)
    ident["ratified_exact_collinearity"] = [
        e for e in ident["exact_collinearity"] if str(e["column"]) not in BINDING_COLUMNS
    ]
    ident["ratified_exact_collinearity_caveat"] = RATIFIED_EXACT_COLLINEARITY_CAVEAT
    ident["dropped_columns"] = dict(dropped_reasons)
    (args.out_dir / "v4_identifiability.json").write_text(
        json.dumps(ident, indent=2, sort_keys=True, default=float)
    )
    # ``passes`` is the suite's own headline and nothing downstream reads it —
    # by design, since it conjoins checks that are BINDING for one column with
    # checks that are PUBLISHED for the rest. Printing and recording it is what
    # stops "false" sitting unread in a committed artifact.
    print(
        f"[screens] identifiability: passes={ident['passes']} "
        f"(published-only for ratified columns), kept {survivors}, "
        f"dropped {dropped_reasons}"
    )
    print(
        f"[screens] ratified exact-collinearity findings (PUBLISHED, not acted on): "
        f"{sorted({str(e['column']) for e in ident['ratified_exact_collinearity']})}"
    )
    l2_design = tuple(SETTLEMENT_FEATURE_NAMES) + tuple(survivors)
    pre_l2 = build_examples(pre, settlement_feature_subset=l2_design, design=SETTLEMENT_DESIGN_V4)
    fresh_l2 = build_examples(
        fresh, settlement_feature_subset=l2_design, design=SETTLEMENT_DESIGN_V4
    )
    l2 = fit_pooled_settlement(pre_l2, l2_design, iters=args.iters)
    if "L2_v4_features" not in args.skip:
        screen(
            "L2_v4_features",
            2,
            len(l2.weights.feature_names) * (1 + len(POSITIONS)),
            pooled_pick_grades(l2.weights, fresh_l2, l2_design),
            {k: float(v) for k, v in l2.metrics["settlement"]["shared_weights"].items()},
            {
                "grouped_cv_nll": l2.metrics["selection"]["cv_nll"],
                "l2_deviation": l2.metrics["l2_deviation"],
                "temperature": l2.metrics["temperature"],
                "dropped_columns": l2.metrics["dropped_columns"],
                "temperature_protocol": "grouped_cv_on_game_seed_joint_with_lambda_dev",
                "selection": l2.metrics["selection"],
                "relational_weights_by_position": l2.metrics["settlement"]["weights"],
                "identifiability_survivors": survivors,
                "identifiability_dropped": dropped_reasons,
                "identifiability_passes": ident["passes"],
                "identifiability_report": "v4_identifiability.json",
                "ratified_exact_collinearity": ident["ratified_exact_collinearity"],
                "ratified_exact_collinearity_caveat": RATIFIED_EXACT_COLLINEARITY_CAVEAT,
                "settlement_design_name": SETTLEMENT_DESIGN_V4,
                "settlement_design": list(l2_design),
            },
            design_label=SETTLEMENT_DESIGN_V4,
            # The v4 columns are published into relational_weights as bare
            # numbers, and one of them (engine_pips_after) is a ridge split of a
            # direction it shares with pips_wheat/ore/sheep. The caveat that
            # says so must travel WITH the numbers: a reader of the exam report
            # sees relational_weights, not the screen's fit block.
            weights_note=(
                "shared_weights is the POOLED component w. The head that "
                "scores draft position p is (w + delta_p) / T; see "
                "fit.relational_weights_by_position for the numbers a position "
                "actually uses. " + RATIFIED_EXACT_COLLINEARITY_CAVEAT
            ),
        )

    # ---- L3: draft-search over the L0 static head as the beam prior ---------
    if "L3_draft_search" not in args.skip:
        # TEMPERATURE PARITY (V4-D1), and this rung is the reason the clause
        # exists: root values here are RAW Charlesworth pinned-yield
        # differences, a completely different scale from the standardised
        # logits the static heads emit, and the selection metric is a paired
        # mean log-probability under a softmax over exactly those numbers.
        # Leaving T at 1.0 would compare an uncalibrated rung against three
        # calibrated ones and call the result architecture.
        #
        # AMENDMENT A1.1: this temperature used to be fitted IN SAMPLE — the
        # beam prior was L0's head fit on all of ``pre``, and the NLL was then
        # minimised on roots produced from those same rows. It is now fitted on
        # OUT-OF-FOLD roots: every row is searched under a prior that never saw
        # its ``game_seed``. The ladder's protocols are not literally uniform
        # (L1/L2 select T jointly with lambda_dev on the pooled grouped CV, and
        # L3 has no lambda_dev), so L3's analogue is L0's — out-of-fold scores,
        # same grouping, same grid, same k — applied at grade time to the
        # full-corpus prior.
        untempered = DraftSearchConfig(beam_width=args.beam_width, design=SETTLEMENT_DESIGN_V3)
        l3_protocol = oof_protocol_for_seeds([int(r["game_seed"]) for r in pre])
        # LAZY, and memoised. The out-of-fold pass below is the ~47-minute half
        # of this rung; computing it eagerly meant --reuse-existing paid for it
        # and then threw the answer away, which made the flag's whole claim
        # ("skips the L3 pass") false.
        l3_temperature_cache: dict[str, Any] = {}

        def l3_temperature() -> dict[str, Any]:
            if not l3_temperature_cache:
                fitted = fit_temperature(
                    out_of_fold_draft_search_scores(
                        pre,
                        config=untempered,
                        iters=args.iters,
                        duplicate_policy=DUPLICATE_POLICY,
                    ),
                    protocol=(
                        f"{l3_protocol}; the LEAF is the pinned "
                        "CHARLESWORTH_V0 yield and is not fitted at all, so there is no "
                        "leaf parameter to hold out. The beam PRIOR is refit per fold and "
                        "never saw the held-out board. No fresh exam pick is scored here."
                    ),
                )
                print(
                    f"[screens] L3 temperature = {fitted['temperature']} "
                    f"(out-of-fold nll {fitted['nll']:.4f})"
                )
                l3_temperature_cache.update(fitted)
            return l3_temperature_cache

        def l3_grades() -> list[PickGrade]:
            config = replace(untempered, temperature=l3_temperature()["temperature"])
            return _draft_search_grades(fresh, v3.scorer.settlement, v3.scorer.road, config)

        screen(
            "L3_draft_search",
            3,
            len(SETTLEMENT_FEATURE_NAMES),
            l3_grades,
            dict(v3.metrics["settlement"]["weights"]),
            lambda: {
                "beam_width": args.beam_width,
                "beam_prior": "L0_v3_pooled",
                "temperature_protocol": l3_protocol,
                "leaf": "pov_neutral_completed_set_value_charlesworth_v0",
                "temperature": l3_temperature()["temperature"],
                "temperature_fit": dict(l3_temperature()),
                "settlement_design_name": SETTLEMENT_DESIGN_V3,
                "settlement_design": list(SETTLEMENT_FEATURE_NAMES),
            },
            design_label=SETTLEMENT_DESIGN_V3,
            weights_note=lambda: (
                "The BEAM PRIOR's weights (L0's static head). They order which "
                "children are expanded; they are not the scored quantity, which "
                "is the backed-up Charlesworth leaf divided by the fitted "
                f"temperature {l3_temperature()['temperature']}."
            ),
        )

    if args.lambda_dev_sensitivity:
        # L2 selects the grid MINIMUM (l2_deviation_boundary: true), which
        # normally argues for extending the grid downward. Extending the
        # DEFAULT would make the committed screen and the frozen artifact
        # unreproducible at HEAD and would imply the refreeze Amendment A1
        # reserves for the owner. So the extension is measured and REPORTED
        # here, beside the number the primary was actually selected on.
        ext = fit_pooled_settlement(
            pre_l2,
            l2_design,
            iters=args.iters,
            l2_deviation_grid=EXTENDED_LAMBDA_DEVIATION_GRID,
        )
        sensitivity = {
            "candidate": "L2_v4_features",
            "question": (
                "L2 selected the MINIMUM of LAMBDA_DEVIATION_GRID. How much "
                "grouped-CV NLL is on the other side of that boundary?"
            ),
            "default_grid": list(LAMBDA_DEVIATION_GRID),
            "extended_grid": list(EXTENDED_LAMBDA_DEVIATION_GRID),
            "selected_on_default": {
                "l2_deviation": l2.metrics["l2_deviation"],
                "temperature": l2.metrics["temperature"],
                "cv_nll": l2.metrics["selection"]["cv_nll"],
            },
            "selected_on_extended": {
                "l2_deviation": ext.metrics["l2_deviation"],
                "temperature": ext.metrics["temperature"],
                "cv_nll": ext.metrics["selection"]["cv_nll"],
            },
            "delta_cv_nll": (
                float(ext.metrics["selection"]["cv_nll"]) - float(l2.metrics["selection"]["cv_nll"])
            ),
            "extended_grid_selection": ext.metrics["selection"],
            "applied_to_primary": False,
            "note": (
                "REPORT ONLY. The frozen scorer_weights_v2.json was selected on "
                "the DEFAULT grid and is unchanged; adopting the extended grid "
                "means refitting and refreezing the primary, which Amendment A1 "
                "reserves for the owner."
            ),
        }
        path = args.out_dir / "v4_lambda_dev_sensitivity.json"
        path.write_text(json.dumps(sensitivity, indent=2, sort_keys=True, default=float))
        print(
            f"[screens] lambda_dev sensitivity: default "
            f"{sensitivity['selected_on_default']['l2_deviation']} "
            f"(cv_nll {sensitivity['selected_on_default']['cv_nll']:.4f}) vs extended "
            f"{sensitivity['selected_on_extended']['l2_deviation']} "
            f"(cv_nll {sensitivity['selected_on_extended']['cv_nll']:.4f}), "
            f"delta {sensitivity['delta_cv_nll']:+.4f} -> {path}"
        )
    missing = [name for name in LADDER_CANDIDATES if name not in {w["name"] for w in written}]
    if missing:
        raise SystemExit(
            f"[screens] refusing to write the family decision: {missing} produced no "
            f"report this run. --skip returns BEFORE the screen, so a skipped rung is "
            f"absent from the ladder rather than carried forward, and a decision built "
            f"from the rest would name a primary chosen out of a partial field. Re-run "
            f"with --reuse-existing (which loads an already-written report from disk) "
            f"instead of --skip."
        )
    decision = family_decision(
        written,
        notes=(
            "Tier 1 only. Fit corpus: the pre-exam rows, deduplicated by "
            f"{DUPLICATE_POLICY!r}. Graded on the fresh D4 exam picks in "
            "retrospective mode, so every report is gate_eligible: false and no "
            "number here is an exam result."
        ),
    )
    decision["generated_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    decision["n_fit_rows"] = len(pre)
    decision["n_graded_picks"] = len(fresh)
    decision["baseline"] = str(args.baseline)
    path = args.out_dir / "v4_family_decision.json"
    path.write_text(json.dumps(decision, indent=2, sort_keys=True, default=float))
    print(f"[screens] primary = {decision['primary']!r} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

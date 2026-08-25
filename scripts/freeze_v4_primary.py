#!/usr/bin/env python
"""V4-D3 — freeze the selected primary candidate's artifact.

Reads ``runs/analysis/v4_family_decision.json``, refits the named primary on the
PRE-EXAM corpus, and writes a version-stamped artifact whose sha256 is printed
for the record. Nothing may be labeled for Tier 2 until this has run: the
deciding exam is only prospective if the artifact predates the picks.

Version axes (V4-D3): the ARTIFACT version is ``v2`` for a static candidate and
``v2d`` for the draft-search rung, with filenames to match. ``FEATURE_VERSION``
is a different axis and is NOT bumped here. State it plainly: V4-D3 as written
bumped the feature version once L2 or L3 won selection, L2 DID win, and this
implementation did not bump it. AMENDMENT A1.2 (2026-08-25) ratifies the
``settlement_design`` dispatch in its place — ``FEATURE_VERSION`` is the
base-design tag, each artifact names its design, and v1 and v2 both stay
loadable at HEAD indefinitely. The authority is A1.2, not V4-D3.

What replaces the guarantee the bump would have given is a design check on the
LOAD side: :func:`catan_rl.setup_phase.pooled_fit.pooled_from_dict` refuses a
payload whose ``settlement_design`` this build does not define, or whose
columns that design does not contain. That is weaker than a version bump and
honestly so: a design stamp catches a changed column SET, never changed
arithmetic inside a design whose name did not move.

Every rung on the ladder can be frozen, not only the one that happened to win:
rung 0 and rung 3 write a STATIC artifact (rung 3's is its beam prior, stamped
``v2d`` with the search configuration in provenance), rungs 1-2 write a pooled
per-position one. A cheapest-first ladder makes a cheap primary the likely
outcome, and a deliverable reachable on one of four outcomes is not a
deliverable.

Usage::

    python scripts/freeze_v4_primary.py \\
        --labels $REPO/data/labels/setup/v1/scenarios.jsonl \\
        --decision runs/analysis/v4_family_decision.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Import the catan_rl that ships WITH this script, not whatever an ambient
# ``.pth`` resolves to. A dev-loop worktree and the main checkout both define
# ``catan_rl``; a measurement run that silently graded through the other tree
# would be unreproducible and undetectable from its own output.
sys.path.insert(0, str(REPO_ROOT / "src"))

from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.corpus import pre_exam_rows, session_metadata
from catan_rl.setup_phase.draft_search import DEFAULT_BEAM_WIDTH
from catan_rl.setup_phase.fit import build_examples, fit_scorer, tempered, training_rows
from catan_rl.setup_phase.pooled_fit import (
    fit_pooled_settlement,
    pooled_to_dict,
    save_pooled_weights,
)
from catan_rl.setup_phase.scorer import save_weights
from catan_rl.setup_phase.scorer_features import SETTLEMENT_DESIGNS

DUPLICATE_POLICY = "first-labeled"

ARTIFACT_VERSION_STATIC = "v2"
ARTIFACT_VERSION_DRAFT_SEARCH = "v2d"

POOLED_RUNGS: tuple[int, ...] = (1, 2)
"""Which ladder rungs freeze as a per-position pooled head. Rung 0 (the shipped
static design refit) and rung 3 (draft search, whose fitted part IS a static
head) both freeze through the static writer."""


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--labels",
        type=Path,
        default=REPO_ROOT / "data" / "labels" / "setup" / "v1" / "scenarios.jsonl",
    )
    parser.add_argument(
        "--decision", type=Path, default=REPO_ROOT / "runs" / "analysis" / "v4_family_decision.json"
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "setup_phase")
    parser.add_argument("--iters", type=int, default=1500)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    decision = json.loads(args.decision.read_text())
    primary = decision.get("primary")
    if primary is None:
        print(
            "[freeze] the family decision names NO primary: every candidate was "
            "killed on the retrospective screen. Nothing to freeze, and nothing "
            "to certify — a prospective session spent on a candidate the cheap "
            "tier already rejected buys nothing."
        )
        return 1

    screen = json.loads((args.decision.parent / f"v4_retro_{primary}.json").read_text())
    fit_block = screen["fit"]
    design_names = fit_block.get("settlement_design")
    design_name = fit_block.get("settlement_design_name")
    if design_names is None or design_name is None:
        raise SystemExit(
            f"[freeze] the {primary!r} screen records no settlement_design"
            f"{'' if design_names is None else '_name'}; refusing to guess which "
            f"columns the frozen artifact should carry."
        )
    if design_name not in SETTLEMENT_DESIGNS:
        raise SystemExit(f"[freeze] unknown settlement_design {design_name!r}")
    rung = int(screen["candidate"]["ladder_rung"])

    rows = load_scenarios(args.labels)
    meta = session_metadata(args.labels.parent)
    pre = training_rows(pre_exam_rows(rows, meta), duplicate_policy=DUPLICATE_POLICY)

    provenance = {
        "spec": "setup-scorer-v4-and-deciding-exam",
        "primary": primary,
        "ladder_rung": rung,
        "selected_by": decision["selection_metric"],
        "family_decision": str(args.decision),
        "labels_path": str(args.labels),
        "corpus": "pre-exam",
        "duplicate_policy": DUPLICATE_POLICY,
        "n_fit_rows": len(pre),
        "settlement_design_name": design_name,
        "settlement_design": list(design_names),
        "git_sha": _git_sha(),
        "fit_date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tier_2_status": "NOT RUN — this artifact has not been certified",
        # D6 asks a caller that reaches for the overwrite escape hatch to record
        # that it did. Legitimate here only while ``tier_2_status`` still reads
        # NOT RUN: once picks have been labeled against a sha, replacing the
        # weights under that stamp rewrites what they were graded by.
        "overwrite": bool(args.overwrite),
    }

    if rung in POOLED_RUNGS:
        examples = build_examples(pre, settlement_feature_subset=design_names, design=design_name)
        result = fit_pooled_settlement(examples, design_names, iters=args.iters)
        version = ARTIFACT_VERSION_STATIC
        path = args.out_dir / f"scorer_weights_{version}.json"
        save_pooled_weights(
            pooled_to_dict(
                result.weights,
                version=version,
                settlement_design=design_name,
                provenance=provenance | {"fit_metrics": result.metrics},
            ),
            path,
            overwrite=args.overwrite,
        )
    else:
        # Rungs 0 and 3. Both freeze a STATIC head: rung 0 IS one, and rung 3's
        # only fitted part is the beam prior that orders its expansions — the
        # backed-up value it scores with is the pinned Charlesworth leaf, which
        # has nothing to fit. The search CONFIGURATION is therefore part of the
        # artifact's identity and is stamped into provenance; a v2d artifact
        # read without it would score a different function.
        version = ARTIFACT_VERSION_DRAFT_SEARCH if rung == 3 else ARTIFACT_VERSION_STATIC
        temperature = float(fit_block.get("temperature", 1.0))
        result = fit_scorer(
            pre,
            version=version,
            iters=args.iters,
            duplicate_policy=DUPLICATE_POLICY,
            settlement_feature_subset=design_names,
            design=design_name,
        )
        # WHERE the temperature goes depends on WHAT it calibrates.
        #
        # Rung 0's temperature calibrates the head's own logits, so folding it
        # into the weights makes the saved artifact the graded model exactly.
        #
        # Rung 3's does NOT. It calibrates the softmax over BACKED-UP
        # CHARLESWORTH LEAF VALUES at the search root — a different quantity in
        # different units from the beam prior's logits. The first cut folded it
        # into the prior's weights anyway, which rescaled the beam ORDERING's
        # inputs (a monotone no-op on the ordering, so it bought nothing) while
        # leaving the root softmax it was fitted for uncalibrated. It is now
        # published as an explicit field of the search CONFIGURATION, which is
        # where ``draft_search.root_scores`` reads it from.
        folded = rung != 3
        provenance = provenance | {
            "temperature": temperature,
            "temperature_fit": fit_block.get("temperature_fit"),
            "temperature_folded_into_weights": folded,
            "fit_metrics": result.metrics,
        }
        if rung == 3:
            provenance = provenance | {
                "draft_search": {
                    "beam_width": int(fit_block.get("beam_width", DEFAULT_BEAM_WIDTH)),
                    "beam_prior": fit_block.get("beam_prior"),
                    "leaf": fit_block.get("leaf"),
                    # The ROOT softmax temperature, applied by root_scores. NOT
                    # folded into the weights below.
                    "root_temperature": temperature,
                    "note": (
                        "These weights are the BEAM PRIOR. Scoring with this "
                        "artifact means running draft_search.root_scores with "
                        "this configuration, not scoring the head directly. That "
                        "is ENFORCED, not merely documented: this artifact "
                        "stamps version 'v2d' and carries this block, and "
                        "SetupScorer.refuse_static_grading raises on either."
                    ),
                },
            }
        scorer = tempered(result.scorer, temperature) if folded else result.scorer
        path = args.out_dir / f"scorer_weights_{version}.json"
        save_weights(replace(scorer, provenance=provenance), path, overwrite=args.overwrite)

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"[freeze] primary={primary!r} (rung {rung}) -> {path}")
    print(f"[freeze] sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

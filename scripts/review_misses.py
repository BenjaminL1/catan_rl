#!/usr/bin/env python3
"""Part A of ``miss-review-and-clarity-ceiling`` — review the clear-misses.

A READ-ONLY sitting over the boards where the owner tagged his pick ``clear``
and the frozen primary disagreed. It writes exactly one file,
``runs/analysis/miss_review_<review_session_id>.json``, and never touches the
label store::

    python scripts/review_misses.py

Controls: ``M`` the formula is wrong and I stand by my pick · ``H`` I concede on
reflection · ``U`` unsure · ``← →`` navigate · ``Q`` quit and write.

**The prose still goes in by hand.** These keystrokes are a triage index over
the misses; ``data/labels/setup/v1/annotations.jsonl`` stays owner-authored,
and the v4 feature set came from eight boards described in sentences, not from
three keys. Nothing here appends to it.

**This is not Part B.** The clear-restricted labeler ceiling is measured in a
SEPARATE later sitting on FRESH boards with the ratified instrument::

    catan-rl-label-setup --replay-boards 10 --no-reveal \\
        --scorer-weights data/setup_phase/scorer_weights_v2.json

That command needs no new code and must not be fused with this one: the reveal
this viewer is built around is exactly what that measurement forbids.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from catan_rl.setup_phase import miss_review

DEFAULT_LABELS = REPO_ROOT / "data" / "labels" / "setup" / "v1" / "scenarios.jsonl"
DEFAULT_ARTIFACT = REPO_ROOT / "data" / "setup_phase" / "scorer_weights_v2.json"
DEFAULT_SCREEN = REPO_ROOT / "runs" / "analysis" / "v4_retro_L2_v4_features.json"
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "analysis"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__ or "")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help="The FROZEN primary whose misses are reviewed. Opened read-only.",
    )
    parser.add_argument(
        "--screen",
        type=Path,
        default=DEFAULT_SCREEN,
        help=(
            "The retrospective screen this review derives from. Its "
            "gate_eligible / exam.mode / exam.note are re-emitted verbatim, and "
            "a missing screen is REFUSED rather than defaulted."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print the derived split and exit without opening a window.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Fails BEFORE the window opens if the screen is missing: discovering it on
    # quit would throw away a completed sitting.
    miss_review.retrospective_stamp(args.screen)

    derivation = miss_review.derive(args.labels, args.artifact)
    print(
        f"[miss-review] {derivation.n_clear_picks} clear picks -> "
        f"{derivation.n_hits} hits / {derivation.n_misses} misses "
        f"(artifact {derivation.artifact_version})"
    )
    if not derivation.misses:
        print("[miss-review] nothing to review.")
        return 0
    if args.list_only:
        for board in derivation.misses:
            print(
                f"  seed {board.game_seed:>10}  pick {board.draft_position}  "
                f"yours {board.owner_settlement_vertex:>3} (rank "
                f"{board.rank_of_pick})  formula {board.formula_top1_vertex:>3}"
            )
        return 0

    state = miss_review.ReviewState(derivation.misses)
    from catan_rl.labeling.miss_review_ui import MissReviewUI

    # ``finally``, not a bare call: the whole value of this sitting is the
    # keystrokes, and a ^C or any pygame fault mid-review would otherwise
    # discard all 20 boards' worth of them and write nothing. ``BaseException``
    # is not caught — ``KeyboardInterrupt`` / ``SystemExit`` still end the
    # process with their own status — but the artifact is on disk first. Same
    # guarantee ``play_vs_model.py`` gives with its ``partial`` records; here
    # ``completed`` is the flag that says which case it is.
    try:
        MissReviewUI(state).run()
    finally:
        payload = miss_review.build_artifact(
            derivation=derivation,
            state=state,
            labels_path=args.labels,
            artifact_path=args.artifact,
            screen_path=args.screen,
        )
        path = miss_review.write_artifact(payload, args.out_dir)
        print(
            f"[miss-review] reviewed {payload['counts']['n_reviewed']}/"
            f"{payload['counts']['n_misses']} (completed={payload['completed']}) -> {path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

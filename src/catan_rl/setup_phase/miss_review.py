"""Part A of ``miss-review-and-clarity-ceiling`` — a READ-ONLY view of the
frozen primary's ``clear``-tagged misses.

The frozen primary (``scorer_weights_v2.json``) is top-1 correct on 38 of the
owner's 58 ``clear``-tagged fresh exam picks. The other 20 are the only
systematic record of where the formula and the owner's stated convictions come
apart, and the v4 feature set was mined from eight such boards described in
prose. This module enumerates those boards and hands them to a viewer. Nothing
here re-picks, re-tags, shuffles, blinds, or writes a label row.

**Why the miss set is DERIVED rather than listed.** The committed screen
(``runs/analysis/v4_retro_L2_v4_features.json``) stores aggregates only — 58
picks, 38 hits — so the identities have to be recovered by re-grading the clear
picks through :meth:`~catan_rl.setup_phase.pooled_fit.LoadedArtifact.pick_grades`,
the same arithmetic the screen ranked the primary by. A hardcoded list would
also be actively wrong: D4's Part B sitting grows the ``clear`` subset, and a
tool that refused a legitimately larger corpus would be a tool that only ever
described 2026-08-27.

**Why it emits no rate.** If the owner re-tags ``clear`` → ``close`` at rate *r*
independently of whether the formula hit, the corrected rate is
``38(1-r) / [(38+20)(1-r)] = 38/58`` for EVERY *r* — the headline is null in
expectation, and what remains is a noise channel on a bar the gate marks
"revisable only upward". So the artifact carries COUNTS and no ratio, its key
set is disjoint from the gate's clause names (:data:`FORBIDDEN_ARTIFACT_KEYS`,
enforced at write time by :func:`assert_not_a_gate_verdict`), and it re-emits
the screen's ``gate_eligible: false`` / retrospective exam note verbatim so a
later reader cannot mistake it for an exam result.

**Why prose still goes in by hand.** ``annotations.jsonl`` is owner-authored
evidence. The keystrokes here are a triage index over the 20 boards — which
ones the owner stands by, which he concedes on reflection — not a substitute
for the descriptions the v4 features actually came from. No machine writes that
file, and this module imports nothing that could.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.corpus import fresh_exam_picks, session_metadata
from catan_rl.setup_phase.gate import PICK_CLARITY_CLEAR, pick_clarity_of
from catan_rl.setup_phase.pooled_fit import LoadedArtifact, load_artifact
from catan_rl.setup_phase.scorer import probabilities, top_k

ARTIFACT_SCHEMA_VERSION: int = 1
ARTIFACT_KIND: str = "miss_review"

TOP_K: int = 5
"""How many of the formula's preferred vertices each board publishes.

Five rather than the whole legal block: the point is to show the owner what the
formula wanted instead of his pick, and a 30-candidate distribution printed on a
board is a wall, not a reading."""

KEY_SCORER_MISS: str = "scorer_miss"
"""The owner looked again and STANDS BY his pick — the formula is wrong here."""

KEY_HINDSIGHT_CONCESSION: str = "hindsight_concession"
"""The owner concedes the formula's pick on reflection."""

KEY_UNSURE: str = "unsure"
"""Neither, recorded as neither. A forced binary would manufacture verdicts."""

REVIEW_KEYSTROKES: tuple[str, ...] = (
    KEY_SCORER_MISS,
    KEY_HINDSIGHT_CONCESSION,
    KEY_UNSURE,
)
"""The whole vocabulary, and DELIBERATELY the existing one.

``scorer_miss`` and ``hindsight_concession`` are already the two ``kind`` values
in ``annotations.jsonl``. Minting new names for the same two judgements would
leave the hand-written rows and the machine-written index describing the same
thing in two spellings — the exact defect the truncated ``scenario_id``s in that
file already demonstrate."""

FORBIDDEN_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {
        # ``report["pass_clauses"]`` as of the ratified gate…
        "anchoring_control",
        "clear_top1_bar",
        "enough_picks",
        "overall_log_prob_ci_lower_gt_0",
        # …and the two verdict spellings a reader scans for.
        "passes",
        "satisfied",
    }
)
"""Key names this artifact must never carry, at any depth.

D3 asks for citation to be made IMPOSSIBLE rather than discouraged, and the
guarantee that buys it is over KEY NAMES: no key anywhere in the payload — at
any nesting depth, ``source`` INCLUDED — is one of the gate's clause names or
verdict spellings, so no field of this file can be lifted into a sentence about
the exam by matching a key. :func:`assert_not_a_gate_verdict` therefore runs
over the WHOLE payload; a subtree exempted from it would be a subtree where
every key added later escapes the check permanently.

It is NOT a guarantee about the file's bytes, and claiming one would be false:
the artifact re-emits the screen's exam note verbatim, and that note contains
the word ``passes`` as prose, so a plain-text grep DOES hit. That hit is the
sentence saying these picks may not be cited as an exam result — the note is
the defence, not a hole in it.

``gate_eligible`` is deliberately absent from this set. D3 positively requires
the artifact to REPORT the screen's ``false``; it does so as
``source.gate_eligible``, beside the ``screen_path`` that says whose verdict it
is. Forbidding a name the artifact is required to carry is what once forced the
guard to skip an entire subtree, which cost more than the name ever did.
``tests/unit/setup_phase/test_miss_review.py`` derives the clause half of this
set from a live gate report AND feeds the guard payloads that violate it, so a
clause renamed in ``gate.py`` — or a guard quietly weakened — fails the test
rather than silently escaping the check."""

_SOURCE_GATE_ELIGIBLE_KEY: str = "gate_eligible"


class MissReviewError(ValueError):
    """The viewer was asked to do something it must not do."""


# ---------------------------------------------------------------------------
# Derivation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReviewBoard:
    """One ``clear``-tagged pick, with the formula's reading of it."""

    scenario_id: str
    session_id: str
    game_seed: int
    draft_position: int
    owner_settlement_vertex: int
    owner_road_edge: int
    formula_top1_vertex: int
    rank_of_pick: int
    owner_pick_probability: float
    owner_pick_log_prob: float
    top_k: tuple[tuple[int, float], ...]
    is_hit: bool
    row: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)
    """The source label row, VERBATIM and read-only.

    Carried so a viewer can rebuild the board through
    :func:`~catan_rl.setup_phase.fit.replay_scenario` without re-opening the
    store, and deliberately NOT emitted by :meth:`to_dict`: the artifact
    identifies a board by ``scenario_id`` / ``game_seed`` / ``draft_position``,
    which pins it exactly, and copying whole rows into a review file would
    create a second, forkable spelling of the corpus."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "session_id": self.session_id,
            "game_seed": self.game_seed,
            "draft_position": self.draft_position,
            "owner_settlement_vertex": self.owner_settlement_vertex,
            "owner_road_edge": self.owner_road_edge,
            "formula_top1_vertex": self.formula_top1_vertex,
            "rank_of_pick": self.rank_of_pick,
            "owner_pick_probability": self.owner_pick_probability,
            "owner_pick_log_prob": self.owner_pick_log_prob,
            "top_k": [{"vertex": vertex, "probability": prob} for vertex, prob in self.top_k],
        }


@dataclass(frozen=True)
class MissDerivation:
    """Every ``clear`` exam pick, split by whether the primary agreed."""

    boards: tuple[ReviewBoard, ...]
    labels_path: Path
    labels_sha256: str
    artifact_path: Path
    artifact_sha256: str
    artifact_version: str

    @property
    def hits(self) -> tuple[ReviewBoard, ...]:
        return tuple(b for b in self.boards if b.is_hit)

    @property
    def misses(self) -> tuple[ReviewBoard, ...]:
        return tuple(b for b in self.boards if not b.is_hit)

    @property
    def n_clear_picks(self) -> int:
        return len(self.boards)

    @property
    def n_hits(self) -> int:
        return len(self.hits)

    @property
    def n_misses(self) -> int:
        return len(self.misses)


def clear_exam_picks(
    rows: Sequence[Mapping[str, Any]], session_meta: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The fresh exam picks the owner tagged ``clear``, in store order."""
    return [
        row
        for row in fresh_exam_picks(rows, session_meta)
        if pick_clarity_of(row) == PICK_CLARITY_CLEAR
    ]


def grade_clear_picks(
    picks: Sequence[dict[str, Any]], artifact: LoadedArtifact
) -> tuple[ReviewBoard, ...]:
    """One :class:`ReviewBoard` per pick, under ``artifact``'s head.

    Grades and distributions come from the SAME dispatch
    (:meth:`LoadedArtifact.pick_distributions`, which
    :meth:`LoadedArtifact.pick_grades` is defined in terms of), so the hit/miss
    split shown to the owner cannot disagree with the probabilities painted
    beside it.
    """
    dists = artifact.pick_distributions(list(picks))
    grades = artifact.pick_grades(list(picks))
    out: list[ReviewBoard] = []
    for row, dist, grade in zip(picks, dists, grades, strict=True):
        probs = probabilities(dist.scores)
        ranked = top_k(dist.scores, TOP_K)
        out.append(
            ReviewBoard(
                scenario_id=str(row["scenario_id"]),
                session_id=str(row["session_id"]),
                game_seed=int(row["game_seed"]),
                draft_position=int(row["draft_position"]),
                owner_settlement_vertex=int(row["settlement_vertex"]),
                owner_road_edge=int(row["road_edge"]),
                formula_top1_vertex=int(grade.top1),
                rank_of_pick=int(grade.rank),
                owner_pick_probability=float(probs[dist.target]),
                owner_pick_log_prob=float(grade.log_prob),
                top_k=tuple((int(dist.candidates[i]), float(probs[i])) for i in ranked),
                is_hit=bool(grade.agree),
                row=dict(row),
            )
        )
    return tuple(out)


def derive(labels_path: Path, artifact_path: Path) -> MissDerivation:
    """Open the store READ-ONLY and enumerate the graded ``clear`` picks.

    The store's sha256 is taken here — before anything downstream runs — and
    carried on the derivation, so :func:`build_artifact` can stamp a genuine
    pre/post pair. ``data/labels/`` is untracked in git, so that pair is the
    only external witness that no original row was mutated (D7).
    """
    labels_path = Path(labels_path)
    artifact_path = Path(artifact_path)
    labels_sha256 = _sha256(labels_path)
    rows = load_scenarios(labels_path)
    meta = session_metadata(labels_path.parent)
    artifact = load_artifact(artifact_path)
    boards = grade_clear_picks(clear_exam_picks(rows, meta), artifact)
    return MissDerivation(
        boards=boards,
        labels_path=labels_path,
        labels_sha256=labels_sha256,
        artifact_path=artifact_path,
        artifact_sha256=_sha256(artifact_path),
        artifact_version=str(artifact.version),
    )


# ---------------------------------------------------------------------------
# Review state (pure — no pygame, no I/O)
# ---------------------------------------------------------------------------
@dataclass
class ReviewState:
    """Where the owner is in the sitting, and what he has said so far.

    Deliberately free of pygame and of the store: the viewer owns pixels and
    events, this owns the two facts the artifact is built from. A board may be
    re-tagged by navigating back to it; the last keystroke wins, because a
    reviewer who changes his mind is the point of showing him the board.
    """

    boards: Sequence[ReviewBoard]
    index: int = 0
    keystrokes: dict[str, str] = field(default_factory=dict)
    reviewed_at: dict[str, str] = field(default_factory=dict)

    @property
    def current(self) -> ReviewBoard | None:
        if 0 <= self.index < len(self.boards):
            return self.boards[self.index]
        return None

    @property
    def n_reviewed(self) -> int:
        return len(self.keystrokes)

    @property
    def is_complete(self) -> bool:
        return self.n_reviewed >= len(self.boards)

    def advance(self, delta: int) -> None:
        """Move the cursor, clamped. Never wraps: wrapping past the last board
        would make "am I done?" a question about the cursor rather than about
        the tags."""
        if not self.boards:
            return
        self.index = max(0, min(len(self.boards) - 1, self.index + delta))

    def tag(self, keystroke: str) -> None:
        """Record a verdict on the current board and step forward."""
        if keystroke not in REVIEW_KEYSTROKES:
            raise MissReviewError(
                f"{keystroke!r} is not a review keystroke; expected one of {REVIEW_KEYSTROKES}"
            )
        board = self.current
        if board is None:
            return
        self.keystrokes[board.scenario_id] = keystroke
        self.reviewed_at[board.scenario_id] = _now()
        self.advance(1)


# ---------------------------------------------------------------------------
# Artifact
# ---------------------------------------------------------------------------
def retrospective_stamp(screen_path: Path) -> dict[str, Any]:
    """``gate_eligible`` / exam mode / exam note, read VERBATIM off the screen.

    REFUSES a missing screen rather than defaulting. The note is the only text
    on the artifact that says these picks are the Tier-1 retrospective set the
    v4 features were mined from; an artifact that dropped it because a path was
    wrong would be an artifact that reads like a fresh measurement.
    """
    screen_path = Path(screen_path)
    if not screen_path.is_file():
        raise MissReviewError(
            f"no retrospective screen at {screen_path}. Part A re-emits that "
            f"report's gate_eligible / exam.mode / exam.note verbatim, and "
            f"without them this artifact cannot say what corpus it describes."
        )
    report = json.loads(screen_path.read_text())
    exam = report.get("exam")
    if not isinstance(exam, dict) or "note" not in exam or "mode" not in exam:
        raise MissReviewError(
            f"the retrospective screen at {screen_path} carries no exam.mode / "
            f"exam.note block to re-emit"
        )
    return {
        "screen_path": str(screen_path),
        _SOURCE_GATE_ELIGIBLE_KEY: bool(report.get("gate_eligible", False)),
        "exam_mode": str(exam["mode"]),
        "exam_note": str(exam["note"]),
    }


def assert_not_a_gate_verdict(payload: Mapping[str, Any]) -> None:
    """Raise if ``payload`` carries a key a reader could cite as a gate clause.

    A write-time guard rather than a review convention: this file's whole
    defence against D3's failure mode is that no forbidden NAME is a key in it,
    and a defence that depends on nobody adding a key later is not one. Pass the
    entire payload — every carve-out is a place the next key added is never
    checked again.
    """
    offending = sorted(_all_keys(payload) & FORBIDDEN_ARTIFACT_KEYS)
    if offending:
        raise MissReviewError(
            f"the miss-review artifact must not carry gate-clause key(s) "
            f"{offending}: no number in it may be cited as an exam result "
            f"(spec D3). Rename the field."
        )


def build_artifact(
    *,
    derivation: MissDerivation,
    state: ReviewState,
    labels_path: Path,
    artifact_path: Path,
    screen_path: Path,
    review_session_id: str | None = None,
) -> dict[str, Any]:
    """The one file Part A writes. Counts only — never a re-scored rate."""
    source = retrospective_stamp(screen_path)
    source_block = {
        "screen_path": source["screen_path"],
        "exam_mode": source["exam_mode"],
        "exam_note": source["exam_note"],
        _SOURCE_GATE_ELIGIBLE_KEY: source[_SOURCE_GATE_ELIGIBLE_KEY],
    }
    payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "kind": ARTIFACT_KIND,
        "review_session_id": review_session_id or uuid.uuid4().hex,
        "generated_at": _now(),
        "note": (
            "READ-ONLY review of the frozen primary's clear-tagged misses "
            "(spec miss-review-and-clarity-ceiling, D1-D3). It writes no label "
            "row, produces no re-scored clear rate — that quantity is null in "
            "expectation — and is not a gate result. Prose evidence still goes "
            "into annotations.jsonl by hand."
        ),
        "identity": {
            "labels_path": str(Path(labels_path)),
            "labels_sha256_before": derivation.labels_sha256,
            "labels_sha256_after": _sha256(Path(labels_path)),
            "scorer_artifact_path": str(derivation.artifact_path),
            "scorer_artifact_sha256": derivation.artifact_sha256,
            "scorer_artifact_version": derivation.artifact_version,
            "git_sha": git_sha(),
        },
        "counts": {
            "n_clear_picks": derivation.n_clear_picks,
            "n_hits": derivation.n_hits,
            "n_misses": derivation.n_misses,
            "n_reviewed": state.n_reviewed,
        },
        "completed": bool(state.is_complete),
        "boards": [
            {
                **board.to_dict(),
                "keystroke": state.keystrokes.get(board.scenario_id),
                "reviewed_at": state.reviewed_at.get(board.scenario_id),
            }
            for board in derivation.misses
        ],
    }
    payload["source"] = source_block
    assert_not_a_gate_verdict(payload)
    return payload


def write_artifact(payload: Mapping[str, Any], out_dir: Path) -> Path:
    """Write ``miss_review_<review_session_id>.json`` under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"miss_review_{payload['review_session_id']}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float))
    return path


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _all_keys(payload: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            out.add(str(key))
            out |= _all_keys(value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            out |= _all_keys(item)
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> str | None:
    """``git rev-parse HEAD``, ``-dirty``-suffixed on a modified tree.

    Same convention (and the same SCOPED dirtiness probe) as
    ``scripts/play_vs_model.py``: unscoped, this repo is dirty essentially
    always — untracked ``data/``, editor scratch — so the suffix would be
    constant and therefore carry no information. Degrades to ``None`` rather
    than raising; a review sitting must never fail over provenance.
    """
    root = Path(__file__).resolve().parents[3]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        sha = head.stdout.strip()
        if not sha:
            return None
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                "src",
                "scripts",
                "crates",
                "configs",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return f"{sha}-dirty" if status.stdout.strip() else sha


__all__ = [
    "ARTIFACT_KIND",
    "ARTIFACT_SCHEMA_VERSION",
    "FORBIDDEN_ARTIFACT_KEYS",
    "KEY_HINDSIGHT_CONCESSION",
    "KEY_SCORER_MISS",
    "KEY_UNSURE",
    "REVIEW_KEYSTROKES",
    "TOP_K",
    "MissDerivation",
    "MissReviewError",
    "ReviewBoard",
    "ReviewState",
    "assert_not_a_gate_verdict",
    "build_artifact",
    "clear_exam_picks",
    "derive",
    "git_sha",
    "grade_clear_picks",
    "retrospective_stamp",
    "write_artifact",
]

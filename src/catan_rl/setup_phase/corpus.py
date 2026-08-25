"""Which label rows belong to which corpus — the neutral row classifier (V4-D2).

Three disjoint populations live in one ``scenarios.jsonl``:

* **replay** rows (``replay_of`` set) — owner-vs-owner self-consistency
  evidence, excluded from every fit by identity;
* **fresh exam** rows — blind-first picks made AFTER a scorer shipped, i.e.
  rows with a resolvable ``scorer_version`` and a known D3 reveal arm. These
  are the D4 exam's population;
* **pre-exam** rows — everything else: picks made when no scorer existed in
  the world, which is what the shipped v1 artifact was fit on.

V4-D2 binds every ladder candidate to the pre-exam rows ALONE, so that grading
on the 279 fresh picks is out-of-sample in the fit channel. That requires the
"is this row fresh?" predicate to be readable from BOTH the fit side and the
gate side.

**Why this module and not :mod:`catan_rl.setup_phase.gate`.** ``gate`` already
imports ``fit`` (for :func:`~catan_rl.setup_phase.fit.settlement_grades`). A
fit-side import of ``gate`` would close that loop. Both read this module
instead; it imports nothing from either, only the label-store vocabulary.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from catan_rl.labeling.store import REVEAL_MODE_NO_REVEAL, REVEAL_MODE_REVEAL

SessionMeta = Mapping[str, Mapping[str, Any]]

CORPUS_ALL: str = "all"
CORPUS_PRE_EXAM: str = "pre-exam"
CORPUS_CHOICES: tuple[str, ...] = (CORPUS_ALL, CORPUS_PRE_EXAM)
"""What ``scripts/fit_setup_scorer.py --corpus`` accepts.

``all`` is the DEFAULT and reproduces every pre-V4 invocation byte-for-byte:
no existing command changes meaning because this module landed."""


def session_metadata(data_dir: Path) -> dict[str, dict[str, Any]]:
    """``session_id -> {"reveal_mode", "scorer_version"}`` from the manifests.

    A ``--no-reveal`` row deliberately carries NO scorer fields of its own
    (acceptance criterion 4) — not even the version stamp — so BOTH the arm and
    the scorer version live at label time are recovered by joining on
    ``session_id``. That is exactly why the manifest records them for both arms.
    """
    out: dict[str, dict[str, Any]] = {}
    sessions = Path(data_dir) / "sessions"
    if not sessions.is_dir():
        return out
    for manifest in sorted(sessions.glob("*/manifest.json")):
        payload = json.loads(manifest.read_text())
        out[str(payload["session_id"])] = {
            "reveal_mode": payload.get("reveal_mode"),
            "scorer_version": payload.get("scorer_version"),
        }
    return out


def reveal_arm(row: Mapping[str, Any], session_meta: SessionMeta) -> str | None:
    """Which D3 arm a row belongs to, or ``None`` if it predates the split."""
    mode = row.get("reveal_mode")
    if mode is not None:
        return str(mode)
    meta = session_meta.get(str(row["session_id"]), {})
    mode = meta.get("reveal_mode")
    return None if mode is None else str(mode)


def scorer_version_of(row: Mapping[str, Any], session_meta: SessionMeta) -> str | None:
    """The scorer version that was LIVE when ``row`` was labeled (D6)."""
    version = row.get("scorer_version")
    if version is not None:
        return str(version)
    meta = session_meta.get(str(row["session_id"]), {})
    version = meta.get("scorer_version")
    return None if version is None else str(version)


def is_replay(row: Mapping[str, Any]) -> bool:
    return row.get("replay_of") is not None


def is_fresh_exam_row(row: Mapping[str, Any], session_meta: SessionMeta) -> bool:
    """True iff ``row`` is one of the D4 exam's fresh blind-first picks."""
    if is_replay(row):
        return False
    if reveal_arm(row, session_meta) not in (REVEAL_MODE_REVEAL, REVEAL_MODE_NO_REVEAL):
        return False
    return scorer_version_of(row, session_meta) is not None


def fresh_exam_picks(
    rows: Iterable[Mapping[str, Any]], session_meta: SessionMeta | None = None
) -> list[dict[str, Any]]:
    """The blind-first picks created AFTER a scorer shipped.

    A pick counts as fresh iff it is not a replay, belongs to a known D3 arm,
    AND has a resolvable ``scorer_version``. The version requirement is what
    keeps a pre-scorer v3 session out: those rows were made with no scorer in
    the world, so they cannot test one — and a session created before any fit
    still carries the default ``reveal`` mode.

    The resolved version is written back onto the returned copy, so downstream
    grading never has to re-do the manifest join.
    """
    meta = dict(session_meta or {})
    out: list[dict[str, Any]] = []
    for row in rows:
        if not is_fresh_exam_row(row, meta):
            continue
        copy = dict(row)
        copy["scorer_version"] = scorer_version_of(row, meta)
        out.append(copy)
    return out


def pre_exam_rows(
    rows: Iterable[Mapping[str, Any]], session_meta: SessionMeta | None = None
) -> list[dict[str, Any]]:
    """The rows a V4 ladder candidate may be fit on: non-replay AND non-fresh.

    The exact complement of :func:`fresh_exam_picks` within the non-replay
    rows, so "fit corpus" and "exam corpus" partition the label store rather
    than merely differing. Replays are dropped here as well, but the fit's own
    :func:`catan_rl.setup_phase.fit.training_rows` drops them again — that is
    deliberate belt-and-braces, since this selector is also read by reporting
    code that never goes through the fit.
    """
    meta = dict(session_meta or {})
    return [dict(row) for row in rows if not is_replay(row) and not is_fresh_exam_row(row, meta)]


def select_corpus(
    rows: Iterable[Mapping[str, Any]],
    corpus: str,
    session_meta: SessionMeta | None = None,
) -> list[dict[str, Any]]:
    """Apply a named ``--corpus`` selection. ``all`` is the identity."""
    if corpus not in CORPUS_CHOICES:
        raise ValueError(f"unknown corpus {corpus!r}; expected one of {CORPUS_CHOICES}")
    if corpus == CORPUS_ALL:
        return [dict(row) for row in rows]
    return pre_exam_rows(rows, session_meta)


__all__ = [
    "CORPUS_ALL",
    "CORPUS_CHOICES",
    "CORPUS_PRE_EXAM",
    "SessionMeta",
    "fresh_exam_picks",
    "is_fresh_exam_row",
    "is_replay",
    "pre_exam_rows",
    "reveal_arm",
    "scorer_version_of",
    "select_corpus",
    "session_metadata",
]

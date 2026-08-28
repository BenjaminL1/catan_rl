"""Part A of ``miss-review-and-clarity-ceiling`` — the read-only miss viewer.

Four things are pinned here, one per acceptance criterion the spec assigns to
this tool. All of them run on a SYNTHETIC store built in ``tmp_path``: the
owner's ``data/labels/**`` is untracked, so it is simply absent in a
``/dev-loop`` worktree and a suite that needed it would silently skip.

  * **AC2, derived** — the miss set comes out of ``LoadedArtifact.pick_grades``
    and moves when the corpus moves. A hardcoded list of 20 scenario ids would
    pass every other test in this module and be wrong the moment Part B grows
    the ``clear`` subset;
  * **AC2, reproduced** — on the owner's checkout only, the real corpus gives
    the committed screen's 38 hits / 20 misses. It reads ``n`` off the screen
    and skips when the live clear count has moved, so it self-invalidates
    instead of going stale;
  * **AC3, disjoint** — the artifact cannot be misread as a gate verdict. The
    forbidden key set is DERIVED from a real gate report rather than copied;
  * **AC4/D7, read-only** — the store's sha256 is unchanged across a run, and
    the run completes with the store file and its directory read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from catan_rl.labeling.session import LabelingSession
from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase import miss_review
from catan_rl.setup_phase.corpus import fresh_exam_picks, session_metadata
from catan_rl.setup_phase.fit import fit_scorer, replay_scenario
from catan_rl.setup_phase.gate import (
    EXAM_MODE_RETROSPECTIVE,
    evaluate_gate,
    pick_clarity_of,
)
from catan_rl.setup_phase.pooled_fit import load_artifact
from catan_rl.setup_phase.scorer import PickGrade, save_weights

REPO_ROOT = Path(__file__).resolve().parents[3]
# ``data/labels/**`` is UNTRACKED, so a /dev-loop worktree has none of it.
# ``CATAN_LABELS_DIR`` points the corpus at a real checkout, exactly as
# ``test_regression_continuity.py`` already does for acceptance criterion 3.
_LABELS_ROOT = Path(os.environ.get("CATAN_LABELS_DIR", REPO_ROOT))
OWNER_LABELS = _LABELS_ROOT / "data" / "labels" / "setup" / "v1" / "scenarios.jsonl"
OWNER_ARTIFACT = REPO_ROOT / "data" / "setup_phase" / "scorer_weights_v2.json"
OWNER_SCREEN = REPO_ROOT / "runs" / "analysis" / "v4_retro_L2_v4_features.json"

BOARDS_PER_ARM = 4


def _legal_pair(scenario: Any, *, nth: int = 0) -> tuple[int, int]:
    corners = np.flatnonzero(scenario.legal_settlement_corners)
    settlement = int(corners[min(nth, len(corners) - 1)])
    edges = np.flatnonzero(scenario.compute_legal_road_edges(settlement))
    return settlement, int(edges[0])


def _flat_grades(n: int) -> list[PickGrade]:
    return [
        PickGrade(log_prob=-5.0, top1=-1, agree=False, in_top3=False, margin=0.0, rank=99)
        for _ in range(n)
    ]


@pytest.fixture()
def corpus(tmp_path: Path) -> dict[str, Any]:
    """A synthetic exam corpus, a fitted artifact, and a retrospective screen.

    Shaped like ``test_gate.py``'s ``exam`` fixture — a pre-scorer seed session
    the fit trains on, then a scorer-stamped session whose picks are the exam —
    because that is the only arrangement ``fresh_exam_picks`` recognises.
    """
    labels = tmp_path / "scenarios.jsonl"

    seed = LabelingSession(data_dir=tmp_path, labeler_id="synthetic", session_seed=5)
    seed.start()
    for _ in range(4 * BOARDS_PER_ARM):
        scenario = seed.current_scenario()
        assert scenario is not None
        pick = _legal_pair(scenario)
        seed.submit(settlement_vertex=pick[0], road_edge=pick[1])
    seed.quit()

    scorer = fit_scorer(load_scenarios(labels), version="v1", seed=0, iters=30).scorer
    artifact_path = tmp_path / "weights_v1.json"
    save_weights(scorer, artifact_path)

    session = LabelingSession(
        data_dir=tmp_path,
        labeler_id="synthetic",
        session_seed=21,
        reveal_mode="no_reveal",
        scorer_version="v1",
    )
    session.start()
    for idx in range(4 * BOARDS_PER_ARM):
        scenario = session.current_scenario()
        assert scenario is not None
        # Alternate WHICH legal corner is taken so the fitted head is right on
        # some picks and wrong on others; a fixture with zero misses could not
        # exercise the split this tool exists to make.
        pick = _legal_pair(scenario, nth=0 if idx % 2 == 0 else 3)
        session.submit(
            settlement_vertex=pick[0],
            road_edge=pick[1],
            pick_clarity="clear",
        )
    session.quit()

    rows = load_scenarios(labels)
    meta = session_metadata(tmp_path)
    picks = fresh_exam_picks(rows, meta)
    grades = load_artifact(artifact_path).pick_grades(picks)
    report = evaluate_gate(
        rows,
        scorers_by_version={"v1": scorer},
        baseline_grades=_flat_grades(len(picks)),
        session_meta=meta,
        min_fresh_picks=1,
        exam_mode=EXAM_MODE_RETROSPECTIVE,
        candidate_version="synthetic",
        candidate_grades=grades,
    )
    screen = tmp_path / "screen.json"
    screen.write_text(json.dumps(report, indent=2, sort_keys=True, default=float))
    return {
        "labels": labels,
        "artifact": artifact_path,
        "screen": screen,
        "report": report,
        "data_dir": tmp_path,
    }


class TestDerivation:
    def test_the_miss_set_is_exactly_the_non_agreeing_pick_grades(
        self, corpus: dict[str, Any]
    ) -> None:
        derivation = miss_review.derive(corpus["labels"], corpus["artifact"])
        rows = load_scenarios(corpus["labels"])
        meta = session_metadata(corpus["data_dir"])
        clear = [r for r in fresh_exam_picks(rows, meta) if pick_clarity_of(r) == "clear"]
        grades = load_artifact(corpus["artifact"]).pick_grades(clear)

        assert derivation.n_clear_picks == len(clear)
        assert [b.scenario_id for b in derivation.misses] == [
            r["scenario_id"] for r, g in zip(clear, grades, strict=True) if not g.agree
        ]
        assert derivation.n_hits + derivation.n_misses == derivation.n_clear_picks
        # The fixture must actually contain both, or this asserts nothing.
        assert derivation.n_misses > 0 and derivation.n_hits > 0

    def test_the_set_MOVES_when_a_row_moves_so_it_cannot_be_hardcoded(
        self, corpus: dict[str, Any], tmp_path: Path
    ) -> None:
        """AC2. Rewrite one miss's settlement to the formula's own top-1 and it
        must become a hit — a tool carrying a frozen list of 20 scenario ids
        would report the same 20 forever."""
        before = miss_review.derive(corpus["labels"], corpus["artifact"])
        target = before.misses[0]

        rows = [json.loads(line) for line in corpus["labels"].read_text().splitlines()]
        for row in rows:
            if row["scenario_id"] != target.scenario_id:
                continue
            row["settlement_vertex"] = target.formula_top1_vertex
            # The road must move with the settlement: a setup road is incident
            # to the settlement just placed, and ``build_examples`` refuses an
            # illegal one rather than scoring it.
            _gen, scenario = replay_scenario(row)
            legal = np.flatnonzero(scenario.compute_legal_road_edges(target.formula_top1_vertex))
            row["road_edge"] = int(legal[0])
        corpus["labels"].write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))

        after = miss_review.derive(corpus["labels"], corpus["artifact"])
        assert target.scenario_id not in {b.scenario_id for b in after.misses}
        assert target.scenario_id in {b.scenario_id for b in after.hits}
        assert after.n_misses == before.n_misses - 1

    def test_every_board_carries_the_formula_distribution_it_was_graded_by(
        self, corpus: dict[str, Any]
    ) -> None:
        derivation = miss_review.derive(corpus["labels"], corpus["artifact"])
        for board in derivation.boards:
            probs = [p for _v, p in board.top_k]
            assert probs == sorted(probs, reverse=True)
            assert board.top_k[0][0] == board.formula_top1_vertex
            assert 0.0 <= board.owner_pick_probability <= 1.0
            assert board.rank_of_pick >= 1
            assert board.is_hit == (board.formula_top1_vertex == board.owner_settlement_vertex)


class TestArtifactCannotBeMisreadAsAGateVerdict:
    def test_the_key_set_is_disjoint_from_the_gates_clause_keys(
        self, corpus: dict[str, Any], tmp_path: Path
    ) -> None:
        """AC3. The forbidden names are DERIVED from a real gate report, so a
        clause renamed in ``gate.py`` cannot quietly fall out of this check."""
        report = corpus["report"]
        forbidden = set(report["pass_clauses"]) | {"passes", "satisfied", "clear_top1_bar"}
        assert forbidden <= miss_review.FORBIDDEN_ARTIFACT_KEYS

        payload = _build(corpus)
        assert _all_keys(payload).isdisjoint(forbidden)

    def test_the_write_time_guard_raises_on_a_forbidden_key_at_any_depth(
        self, corpus: dict[str, Any]
    ) -> None:
        """AC3, the MECHANISM rather than one payload.

        The disjointness assertion above holds identically if
        ``assert_not_a_gate_verdict`` is deleted, so on its own it witnesses
        today's key set and not the guard that keeps tomorrow's honest. This
        drives the guard in both directions, and it drives it INSIDE ``source``
        — the subtree a carve-out for ``gate_eligible`` once exempted, where
        every later key would have escaped the check for good.
        """
        payload = _build(corpus)
        miss_review.assert_not_a_gate_verdict(payload)  # the real artifact is clean

        assert miss_review.FORBIDDEN_ARTIFACT_KEYS
        for name in sorted(miss_review.FORBIDDEN_ARTIFACT_KEYS):
            with pytest.raises(miss_review.MissReviewError, match=name):
                miss_review.assert_not_a_gate_verdict({**payload, name: True})
            with pytest.raises(miss_review.MissReviewError, match=name):
                miss_review.assert_not_a_gate_verdict(
                    {**payload, "source": {**payload["source"], name: True}}
                )
            with pytest.raises(miss_review.MissReviewError, match=name):
                miss_review.assert_not_a_gate_verdict({"boards": [{name: True}]})

    def test_it_re_emits_the_retrospective_stamp_verbatim(self, corpus: dict[str, Any]) -> None:
        payload = _build(corpus)
        screen = json.loads(corpus["screen"].read_text())
        assert payload["source"]["gate_eligible"] is False
        assert payload["source"]["exam_mode"] == EXAM_MODE_RETROSPECTIVE
        assert payload["source"]["exam_note"] == screen["exam"]["note"]

    def test_it_REFUSES_without_the_screen_it_derives_from(
        self, corpus: dict[str, Any], tmp_path: Path
    ) -> None:
        """The note is not optional: it is the only thing on the artifact that
        says these 58 picks are the retrospective set."""
        with pytest.raises(miss_review.MissReviewError, match="retrospective screen"):
            miss_review.retrospective_stamp(tmp_path / "absent.json")

    def test_no_rate_is_emitted_anywhere_only_counts(self, corpus: dict[str, Any]) -> None:
        """D3. The re-scored clear rate is null in expectation, so it is not
        emitted under ANY spelling."""
        payload = _build(corpus)
        counts = payload["counts"]
        assert set(counts) == {"n_clear_picks", "n_hits", "n_misses", "n_reviewed"}
        assert all(isinstance(v, int) for v in counts.values())
        assert not [
            k for k in _all_keys(payload) if k == "rate" or k.endswith("_rate") or "top1_bar" in k
        ]


class TestReadOnly:
    def test_a_run_leaves_the_store_byte_identical_and_stamps_both_hashes(
        self, corpus: dict[str, Any], tmp_path: Path
    ) -> None:
        """AC4 / D7. ``data/labels/`` is untracked, so this test is the only
        witness that no original row was mutated."""
        labels: Path = corpus["labels"]
        before = hashlib.sha256(labels.read_bytes()).hexdigest()

        data_dir: Path = corpus["data_dir"]
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        labels.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        data_dir.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
        try:
            payload = _build(corpus, out_dir=out_dir)
        finally:
            data_dir.chmod(stat.S_IRWXU)
            labels.chmod(stat.S_IRUSR | stat.S_IWUSR)

        after = hashlib.sha256(labels.read_bytes()).hexdigest()
        assert before == after
        assert payload["identity"]["labels_sha256_before"] == before
        assert payload["identity"]["labels_sha256_after"] == after

    def test_the_written_file_is_named_for_the_review_session(
        self, corpus: dict[str, Any], tmp_path: Path
    ) -> None:
        payload = _build(corpus)
        out_dir = tmp_path / "written"
        path = miss_review.write_artifact(payload, out_dir)
        assert path.name == f"miss_review_{payload['review_session_id']}.json"
        assert json.loads(path.read_text())["identity"] == payload["identity"]


class TestOwnerCorpus:
    """Runs only where ``data/labels/**`` exists — the owner's checkout."""

    @pytest.mark.skipif(
        not (OWNER_LABELS.is_file() and OWNER_ARTIFACT.is_file() and OWNER_SCREEN.is_file()),
        reason="the owner's untracked label corpus / committed screen is absent",
    )
    def test_the_real_corpus_reproduces_the_committed_screens_split(self) -> None:
        screen = json.loads(OWNER_SCREEN.read_text())
        clear = screen["clarity"]["clear"]["scorer"]
        derivation = miss_review.derive(OWNER_LABELS, OWNER_ARTIFACT)
        if derivation.n_clear_picks != clear["n"]:
            pytest.skip(
                f"the live clear subset has moved ({derivation.n_clear_picks} vs "
                f"{clear['n']} in the screen); re-measure the screen rather than "
                f"comparing against a superseded one"
            )
        assert derivation.n_hits == clear["n_hits"]
        assert derivation.n_misses == clear["n"] - clear["n_hits"]


class TestReviewState:
    def test_a_keystroke_tags_the_current_board_and_advances(self, corpus: dict[str, Any]) -> None:
        derivation = miss_review.derive(corpus["labels"], corpus["artifact"])
        state = miss_review.ReviewState(derivation.misses)
        first = state.current
        assert first is not None
        state.tag(miss_review.KEY_SCORER_MISS)
        assert state.keystrokes[first.scenario_id] == miss_review.KEY_SCORER_MISS
        assert state.index == 1

    def test_an_unreviewed_board_leaves_the_artifact_incomplete(
        self, corpus: dict[str, Any]
    ) -> None:
        payload = _build(corpus, tag_all=False)
        assert payload["completed"] is False
        assert payload["counts"]["n_reviewed"] < payload["counts"]["n_misses"]

    def test_an_unknown_keystroke_is_refused(self, corpus: dict[str, Any]) -> None:
        derivation = miss_review.derive(corpus["labels"], corpus["artifact"])
        state = miss_review.ReviewState(derivation.misses)
        with pytest.raises(miss_review.MissReviewError, match="keystroke"):
            state.tag("definitely-not-a-keystroke")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _all_keys(payload: Any) -> set[str]:
    """Every mapping key anywhere in ``payload``, recursively."""
    out: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            out.add(str(key))
            out |= _all_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            out |= _all_keys(item)
    return out


def _build(corpus: dict[str, Any], *, tag_all: bool = True, out_dir: Path | None = None) -> Any:
    derivation = miss_review.derive(corpus["labels"], corpus["artifact"])
    state = miss_review.ReviewState(derivation.misses)
    limit = len(derivation.misses) if tag_all else max(len(derivation.misses) - 1, 0)
    for _ in range(limit):
        state.tag(miss_review.KEY_SCORER_MISS)
    payload = miss_review.build_artifact(
        derivation=derivation,
        state=state,
        labels_path=corpus["labels"],
        artifact_path=corpus["artifact"],
        screen_path=corpus["screen"],
    )
    if out_dir is not None:
        miss_review.write_artifact(payload, out_dir)
    assert os.path.isfile(corpus["labels"])
    return payload

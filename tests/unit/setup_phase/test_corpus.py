"""V4-D2: the pre-exam / fresh-exam partition of the label store.

Every ladder candidate is fit on the pre-exam rows ALONE, so that the 279 fresh
picks are out-of-sample in the FIT channel. That only means something if
"pre-exam" is the exact complement of "fresh exam" — a selector that merely
differs would leave rows in both populations and re-open the leak the two-tier
design exists to close.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from catan_rl.labeling.session import LabelingSession
from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.corpus import (
    CORPUS_ALL,
    CORPUS_PRE_EXAM,
    fresh_exam_picks,
    is_replay,
    pre_exam_rows,
    select_corpus,
    session_metadata,
)


def _legal_pair(scenario, *, nth: int = 0) -> tuple[int, int]:
    corners = np.flatnonzero(scenario.legal_settlement_corners)
    settlement = int(corners[min(nth, len(corners) - 1)])
    edges = np.flatnonzero(scenario.compute_legal_road_edges(settlement))
    return settlement, int(edges[0])


@pytest.fixture()
def store(tmp_path: Path):
    """Three populations in one store: pre-exam, fresh exam, replay."""
    pre = LabelingSession(data_dir=tmp_path, labeler_id="ben", session_seed=5)
    pre.start()
    for _ in range(8):  # two boards, no scorer in the world yet
        scenario = pre.current_scenario()
        assert scenario is not None
        pick = _legal_pair(scenario)
        pre.submit(settlement_vertex=pick[0], road_edge=pick[1])
    pre.quit()

    fresh = LabelingSession(
        data_dir=tmp_path,
        labeler_id="ben",
        session_seed=21,
        reveal_mode="no_reveal",
        scorer_version="v1",
    )
    fresh.start()
    for _ in range(4):
        scenario = fresh.current_scenario()
        assert scenario is not None
        pick = _legal_pair(scenario)
        fresh.submit(settlement_vertex=pick[0], road_edge=pick[1])
    fresh.quit()

    replay = LabelingSession(data_dir=tmp_path, labeler_id="ben", replay_of_session=pre.session_id)
    replay.start()
    while (scenario := replay.current_scenario()) is not None:
        pick = _legal_pair(scenario, nth=1)
        replay.submit(settlement_vertex=pick[0], road_edge=pick[1])
    replay.quit()

    rows = load_scenarios(tmp_path / "scenarios.jsonl")
    return tmp_path, rows


class TestPartition:
    def test_pre_exam_is_the_exact_complement_of_fresh_within_non_replays(self, store) -> None:
        data_dir, rows = store
        meta = session_metadata(data_dir)
        pre = {r["scenario_id"] for r in pre_exam_rows(rows, meta)}
        fresh = {r["scenario_id"] for r in fresh_exam_picks(rows, meta)}
        non_replay = {r["scenario_id"] for r in rows if not is_replay(r)}
        assert pre and fresh  # the fixture really has both populations
        assert pre.isdisjoint(fresh)
        assert pre | fresh == non_replay

    def test_replays_are_in_neither_population(self, store) -> None:
        data_dir, rows = store
        meta = session_metadata(data_dir)
        replays = {r["scenario_id"] for r in rows if is_replay(r)}
        assert replays
        assert replays.isdisjoint({r["scenario_id"] for r in pre_exam_rows(rows, meta)})
        assert replays.isdisjoint({r["scenario_id"] for r in fresh_exam_picks(rows, meta)})

    def test_the_shipped_artifact_s_corpus_is_the_pre_exam_one(self, store) -> None:
        """The rows with no resolvable ``scorer_version`` — the ones labeled
        when no scorer existed — are exactly what ``pre-exam`` keeps."""
        data_dir, rows = store
        meta = session_metadata(data_dir)
        for row in pre_exam_rows(rows, meta):
            assert row.get("scorer_version") is None
            assert meta.get(str(row["session_id"]), {}).get("scorer_version") is None


class TestSelectCorpus:
    def test_all_is_the_identity_so_no_existing_invocation_changes_meaning(self, store) -> None:
        data_dir, rows = store
        selected = select_corpus(rows, CORPUS_ALL, session_metadata(data_dir))
        assert [r["scenario_id"] for r in selected] == [r["scenario_id"] for r in rows]

    def test_pre_exam_selection_drops_the_fresh_picks(self, store) -> None:
        data_dir, rows = store
        meta = session_metadata(data_dir)
        selected = select_corpus(rows, CORPUS_PRE_EXAM, meta)
        assert {r["scenario_id"] for r in selected} == {
            r["scenario_id"] for r in pre_exam_rows(rows, meta)
        }

    def test_unknown_corpus_is_refused(self, store) -> None:
        _data_dir, rows = store
        with pytest.raises(ValueError, match="unknown corpus"):
            select_corpus(rows, "everything", {})


class TestReadOnly:
    def test_the_selectors_never_hand_back_the_caller_s_row_objects(self, store) -> None:
        """The label store is read-only evidence (V4-D6): no code path in this
        slice may mutate an owner row. Copies make that structural — a caller
        that writes into a returned row cannot reach the corpus."""
        data_dir, rows = store
        meta = session_metadata(data_dir)
        for selected in (pre_exam_rows(rows, meta), fresh_exam_picks(rows, meta)):
            for row in selected:
                assert all(row is not original for original in rows)

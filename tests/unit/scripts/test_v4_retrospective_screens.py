"""Unit tests for ``scripts/run_v4_retrospective_screens.py``.

Two things are only testable here, and both are about a committed number's
inputs rather than about the arithmetic (which lives in ``setup_phase`` and is
tested there):

  * **the reuse contract** — ``--reuse-existing`` loads a report off disk, and
    until now that report carried no record of what it was measured under. A
    stamped report is validated key by key and REFUSES on a corpus it does not
    share; a report written before the stamp existed is reused, marked
    ``reused_unstamped``, and never refused, because there is nothing to check;
  * **laziness** — the L3 rung's fitted temperature costs ~47 minutes, and a
    reused L3 must never pay for it. That is asserted by making the expensive
    call raise, not by reading the code.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_CLI = Path(__file__).resolve().parents[3] / "scripts" / "run_v4_retrospective_screens.py"
_spec = importlib.util.spec_from_file_location("run_v4_retrospective_screens_module", _CLI)
assert _spec is not None and _spec.loader is not None
screens = importlib.util.module_from_spec(_spec)
sys.modules["run_v4_retrospective_screens_module"] = screens
_spec.loader.exec_module(screens)


@pytest.fixture()
def labels(tmp_path: Path) -> Path:
    path = tmp_path / "scenarios.jsonl"
    path.write_text('{"scenario_id": "a"}\n')
    return path


def _write_manifest(data_dir: Path, session_id: str, **fields: Any) -> Path:
    """One ``sessions/<id>/manifest.json`` beside a label store."""
    path = data_dir / "sessions" / session_id / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"session_id": session_id, "reveal_mode": "reveal"}
    payload.update(fields)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def _stamp(labels: Path, **overrides: Any) -> dict[str, Any]:
    base = dict(
        labels_path=labels,
        labels_sha256=screens._sha256(labels),
        session_manifests_sha256=screens._session_manifests_sha256(labels.parent),
        baseline=Path("/anchors/ptr_v1_u500.pt"),
        iters=1500,
        git_sha="abc1234",
    )
    base.update(overrides)
    return screens.screen_provenance(**base)


class TestScreenProvenance:
    def test_a_stamp_round_trips_its_inputs(self, labels: Path) -> None:
        stamp = _stamp(labels)
        assert stamp["labels_path"] == str(labels)
        assert stamp["labels_sha256"] == screens._sha256(labels)
        assert stamp["baseline"] == "/anchors/ptr_v1_u500.pt"
        assert stamp["iters"] == 1500
        assert stamp["git_sha"] == "abc1234"
        assert stamp["generated_at"].endswith("Z")

    def test_beam_width_is_recorded_for_the_search_rung_ONLY(self, labels: Path) -> None:
        """It changes only L3's numbers. Recording it on L0-L2 would refuse a
        perfectly valid reuse the first time the beam is retuned."""
        assert "beam_width" not in _stamp(labels)
        assert _stamp(labels, beam_width=8)["beam_width"] == 8


class TestReuseSource:
    def test_matching_inputs_reuse_cleanly(self, labels: Path) -> None:
        stamp = _stamp(labels)
        source, generated_at = screens.reuse_source("L3_draft_search", {"provenance": stamp}, stamp)
        assert source == screens.SCREEN_SOURCE_REUSED
        assert generated_at == stamp["generated_at"]

    def test_a_different_corpus_REFUSES_and_names_both_values(self, labels: Path) -> None:
        recorded = _stamp(labels, labels_sha256="deadbeef")
        current = _stamp(labels)
        with pytest.raises(screens.ScreenReuseError) as excinfo:
            screens.reuse_source("L2_v4_features", {"provenance": recorded}, current)
        message = str(excinfo.value)
        assert "L2_v4_features" in message
        assert "deadbeef" in message
        assert current["labels_sha256"] in message

    def test_a_different_path_to_the_SAME_corpus_does_not_refuse(self, labels: Path) -> None:
        """``labels_sha256`` is the identity check; the absolute path is not.
        A dev-loop worktree reaches the owner's store by another path."""
        recorded = _stamp(labels, labels_path=Path("/elsewhere/scenarios.jsonl"))
        current = _stamp(labels)
        source, _ = screens.reuse_source("L0_v3_pooled", {"provenance": recorded}, current)
        assert source == screens.SCREEN_SOURCE_REUSED

    def test_a_different_git_sha_does_not_refuse(self, labels: Path) -> None:
        """The flag exists to carry an expensive rung across a code change to a
        cheap one; refusing on HEAD would refuse every use of it."""
        recorded = _stamp(labels, git_sha="0000000")
        source, _ = screens.reuse_source(
            "L3_draft_search", {"provenance": recorded}, _stamp(labels)
        )
        assert source == screens.SCREEN_SOURCE_REUSED

    def test_an_EDITED_session_manifest_REFUSES_even_on_an_identical_corpus(
        self, labels: Path
    ) -> None:
        """D8. ``fresh_exam_picks`` reads the exam population through
        ``session_metadata(data_dir)``, i.e. out of ``sessions/*/manifest.json``
        — and ``labels_sha256`` does not cover those files. Flipping a
        manifest's ``reveal_mode`` moves rows in and out of the exam without
        touching a single byte of ``scenarios.jsonl``, so a reuse validated on
        the corpus hash alone would rank a number measured over a DIFFERENT
        population. (Not "this tool adds rows" — adding rows is already caught
        by the corpus hash, and nothing here adds any.)"""
        _write_manifest(labels.parent, "sess-a", reveal_mode="reveal")
        recorded = _stamp(labels)
        _write_manifest(labels.parent, "sess-a", reveal_mode="no_reveal")
        current = _stamp(labels)

        assert recorded["labels_sha256"] == current["labels_sha256"]
        assert recorded["session_manifests_sha256"] != current["session_manifests_sha256"]
        with pytest.raises(screens.ScreenReuseError, match="session_manifests_sha256"):
            screens.reuse_source("L2_v4_features", {"provenance": recorded}, current)

    def test_unchanged_manifests_reuse_cleanly(self, labels: Path) -> None:
        _write_manifest(labels.parent, "sess-a")
        _write_manifest(labels.parent, "sess-b")
        recorded = _stamp(labels)
        source, _ = screens.reuse_source("L2_v4_features", {"provenance": recorded}, _stamp(labels))
        assert source == screens.SCREEN_SOURCE_REUSED

    def test_a_report_stamped_BEFORE_the_manifest_hash_existed_still_reuses(
        self, labels: Path
    ) -> None:
        """The four committed screens carry no ``provenance`` at all, and an
        intermediate vintage could carry one without this key. The key-by-key
        loop skips keys absent from either side, so neither is refused."""
        recorded = _stamp(labels)
        del recorded["session_manifests_sha256"]
        source, _ = screens.reuse_source("L0_v3_pooled", {"provenance": recorded}, _stamp(labels))
        assert source == screens.SCREEN_SOURCE_REUSED

    def test_an_unstamped_report_reuses_without_validation(self, labels: Path) -> None:
        source, generated_at = screens.reuse_source(
            "L1_per_position_v3", {"overall": {}}, _stamp(labels)
        )
        assert source == screens.SCREEN_SOURCE_REUSED_UNSTAMPED
        assert generated_at is None


class TestScreenEntry:
    def test_a_reused_rung_NEVER_pays_for_its_measurement(
        self, labels: Path, tmp_path: Path
    ) -> None:
        """The finding this closes: L3's ~47-minute out-of-fold temperature fit
        ran above the reuse short-circuit, so ``--reuse-existing`` paid for it
        and then threw the answer away. A ``measure`` that raises is the only
        honest way to assert it is not called."""
        stamp = _stamp(labels, beam_width=8)
        path = tmp_path / "v4_retro_L3_draft_search.json"
        path.write_text(json.dumps({"overall": {}, "provenance": stamp}))

        def measure() -> dict[str, Any]:
            raise AssertionError("the expensive L3 pass ran on a REUSED rung")

        entry = screens.screen_entry(
            "L3_draft_search",
            3,
            9,
            path=path,
            reuse=True,
            provenance=stamp,
            measure=measure,
        )
        assert entry["source"] == screens.SCREEN_SOURCE_REUSED
        assert entry["report_generated_at"] == stamp["generated_at"]
        assert entry["report_path"] == str(path)

    def test_a_missing_report_is_MEASURED_even_under_reuse(
        self, labels: Path, tmp_path: Path
    ) -> None:
        stamp = _stamp(labels)
        entry = screens.screen_entry(
            "L2_v4_features",
            2,
            105,
            path=tmp_path / "absent.json",
            reuse=True,
            provenance=stamp,
            measure=lambda: {"overall": {}},
        )
        assert entry["source"] == screens.SCREEN_SOURCE_MEASURED
        assert entry["report_generated_at"] == stamp["generated_at"]

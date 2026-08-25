"""The labeling CLI must be able to stamp the FROZEN PRIMARY (V4-D3).

Tier 2 is a ``--no-reveal`` session labeled AFTER the primary's artifact is
frozen, and ``--no-reveal`` REQUIRES ``--scorer-weights`` because the manifest's
version stamp is what makes a control pick countable to the D4 gate. L2 won
selection, so the frozen primary is a per-position POOLED artifact — and a CLI
that could only open a ``SetupScorer`` would make that freeze unlabelable, i.e.
would leave the deciding exam with no runnable path at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from catan_rl.cli import label_setup

ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "data" / "setup_phase"
STATIC_V1 = ARTIFACT_DIR / "scorer_weights_v1.json"
POOLED_V2 = ARTIFACT_DIR / "scorer_weights_v2.json"


class _FakeSession:
    """Stands in for the real session so no window is ever opened."""

    instances: list[_FakeSession] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.session_id = "0" * 32
        self.replay_of_session = None
        self.scenarios_path = Path("/dev/null")
        self.scenarios_completed = 0
        self._quit = True
        type(self).instances.append(self)

    def start(self) -> None: ...

    def total_scenarios_in_dataset(self) -> int:
        return 0


class _FakeUI:
    last_scorer: Any = "unset"

    def __init__(self, *, session: Any, screen_size: Any, scorer: Any) -> None:
        type(self).last_scorer = scorer

    def run(self) -> None: ...


@pytest.fixture()
def headless(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeSession.instances.clear()
    _FakeUI.last_scorer = "unset"
    monkeypatch.setattr(label_setup, "LabelingSession", _FakeSession)
    monkeypatch.setattr(label_setup, "LabelingUI", _FakeUI)


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *argv: str) -> int:
    monkeypatch.setattr(
        "sys.argv",
        ["label_setup", "--data-dir", str(tmp_path), *argv],
    )
    return label_setup.main()


@pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen")
@pytest.mark.usefixtures("headless")
class TestThePooledPrimary:
    def test_no_reveal_accepts_it_and_stamps_its_version(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert _run(monkeypatch, tmp_path, "--no-reveal", "--scorer-weights", str(POOLED_V2)) == 0
        assert _FakeSession.instances[-1].kwargs["scorer_version"] == "v2"
        # The control arm is enforced at the UI too: a scorer the renderer
        # cannot see is a scorer that cannot anchor.
        assert _FakeUI.last_scorer is None

    def test_reveal_mode_REFUSES_it_rather_than_showing_half_an_opinion(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A pooled artifact carries a settlement head only — no road head — so
        the post-submit overlay cannot be drawn from it."""
        with pytest.raises(SystemExit):
            _run(monkeypatch, tmp_path, "--scorer-weights", str(POOLED_V2))


@pytest.mark.skipif(not STATIC_V1.is_file(), reason="v1 artifact not present")
@pytest.mark.usefixtures("headless")
class TestTheStaticArtifactIsUnaffected:
    def test_reveal_mode_still_hands_the_scorer_to_the_ui(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert _run(monkeypatch, tmp_path, "--scorer-weights", str(STATIC_V1)) == 0
        assert _FakeSession.instances[-1].kwargs["scorer_version"] == "v1"
        assert _FakeUI.last_scorer is not None

    def test_no_reveal_still_requires_an_artifact(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with pytest.raises(SystemExit):
            _run(monkeypatch, tmp_path, "--no-reveal")

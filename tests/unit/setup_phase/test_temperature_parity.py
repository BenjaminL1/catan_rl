"""V4-D1's TEMPERATURE PARITY clause, as a test rather than as a docstring.

The spec binds the treatment to the whole ladder — "root softmax temperature
fit by grouped CV — and EVERY candidate on the ladder gets the same
fitted-temperature treatment (parity)" — and the reason is not tidiness. The
selection metric is a paired mean log-probability under a softmax over each
candidate's RAW scores, which is not invariant to scale, and L3's scores are
Charlesworth pinned-yield differences while L1/L2's are standardised logits. A
ladder where only some rungs are calibrated compares tuning against
architecture, which is exactly what the ladder exists NOT to do.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from catan_rl.labeling.session import LabelingSession
from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.draft_search import DraftSearchConfig, root_values
from catan_rl.setup_phase.fit import (
    IN_SAMPLE_FALLBACK_PROTOCOL,
    OOF_PROTOCOL,
    TEMPERATURE_GRID,
    FitError,
    fit_scorer,
    fit_temperature,
    folds_by_game_seed,
    oof_protocol_for_seeds,
    out_of_fold_draft_search_scores,
    replay_scenario,
    tempered,
)
from catan_rl.setup_phase.scorer import ScorerWeights, SetupScorer

ANALYSIS_DIR = Path(__file__).resolve().parents[3] / "runs" / "analysis"
SCREENS = sorted(ANALYSIS_DIR.glob("v4_retro_*.json"))


def _scored(scale: float, n: int = 400) -> list[tuple[np.ndarray, int]]:
    """Labels drawn from a softmax at temperature 1 over utilities ``u``, with
    the OBSERVED scores handed over as ``u * scale``.

    The best-calibrated temperature for such a corpus is ``scale`` — that is the
    factor that undoes the rescaling — so this fixture measures exactly the
    dependence the parity clause is about: two rungs whose scores live on
    different scales need different temperatures to be graded by the same
    log-probability metric.
    """
    rng = np.random.default_rng(0)
    out: list[tuple[np.ndarray, int]] = []
    for _ in range(n):
        u = rng.normal(0.0, 1.0, size=6)
        p = np.exp(u - u.max())
        p /= p.sum()
        out.append((u * scale, int(rng.choice(6, p=p))))
    return out


class TestFitTemperature:
    def test_it_returns_the_grid_minimiser(self) -> None:
        report = fit_temperature(_scored(1.0), protocol="unit-test")
        best = min(report["grid"], key=lambda r: r["nll"])
        assert report["temperature"] == best["temperature"]
        assert report["nll"] == pytest.approx(best["nll"])

    def test_the_chosen_temperature_tracks_the_SCALE_of_the_scores(self) -> None:
        """The whole point. Ten-times-larger scores want a larger temperature,
        so a rung whose scores live on a different scale and is left at T=1.0
        is being graded on a metric it was never calibrated for."""
        sharp = fit_temperature(_scored(0.7), protocol="unit-test")["temperature"]
        broad = fit_temperature(_scored(1.5), protocol="unit-test")["temperature"]
        assert sharp == pytest.approx(0.7)
        assert broad == pytest.approx(1.5)

    def test_a_selection_at_an_END_of_the_grid_is_flagged(self) -> None:
        report = fit_temperature(_scored(20.0), protocol="unit-test")
        assert report["temperature"] == max(TEMPERATURE_GRID)
        assert report["boundary"] is True
        assert max(TEMPERATURE_GRID) in TEMPERATURE_GRID

    def test_the_protocol_is_recorded_because_two_protocols_are_not_one_number(
        self,
    ) -> None:
        report = fit_temperature(_scored(1.0), protocol="grouped_cv_out_of_fold")
        assert report["protocol"] == "grouped_cv_out_of_fold"

    def test_it_refuses_an_empty_corpus(self) -> None:
        with pytest.raises(FitError, match="zero scored examples"):
            fit_temperature([], protocol="unit-test")


class TestTempered:
    def _scorer(self) -> SetupScorer:
        head = ScorerWeights(
            feature_names=("a", "b"),
            weights=np.array([2.0, -4.0]),
            mean=np.zeros(2),
            scale=np.ones(2),
        )
        return SetupScorer(settlement=head, road=head, version="t", provenance={})

    def test_the_settlement_head_is_divided_and_the_road_head_is_not(self) -> None:
        """The temperature calibrates the SETTLEMENT choice distribution the
        exam grades. Folding it into the road head would silently recalibrate a
        distribution nothing here measures."""
        out = tempered(self._scorer(), 2.0)
        assert out.settlement.weights == pytest.approx(np.array([1.0, -2.0]))
        assert out.road.weights == pytest.approx(np.array([2.0, -4.0]))

    def test_a_non_positive_temperature_is_refused(self) -> None:
        with pytest.raises(FitError, match="temperature must be positive"):
            tempered(self._scorer(), 0.0)


@pytest.mark.skipif(not SCREENS, reason="no committed screens in this checkout")
class TestEveryCommittedScreenRecordsAFittedTemperature:
    """The parity clause read off the committed audit record itself.

    This is the check that would have caught the shipped defect: L3 was
    constructed as ``DraftSearchConfig(beam_width=..., design=...)`` and its
    ``fit`` block carried no temperature key at all, while L1's recorded 1.0 and
    L2's 1.2.
    """

    @pytest.mark.parametrize("path", SCREENS, ids=lambda p: p.stem)
    def test_the_fit_block_names_a_temperature_and_its_protocol(self, path: Path) -> None:
        fit = json.loads(path.read_text())["fit"]
        assert "temperature" in fit, f"{path.name} records no fitted temperature"
        assert float(fit["temperature"]) > 0.0
        protocol = fit.get("temperature_protocol") or fit["temperature_fit"]["protocol"]
        assert protocol

    @pytest.mark.parametrize("path", SCREENS, ids=lambda p: p.stem)
    def test_the_exam_block_names_the_design_the_candidate_was_GRADED_on(self, path: Path) -> None:
        """``evaluate_gate``'s default landed ``v3`` in every screen, including
        the v4 rung — a straight falsehood in three of the four."""
        report = json.loads(path.read_text())
        assert report["exam"]["settlement_design"] == report["fit"]["settlement_design_name"]


# ---------------------------------------------------------------------------
# AMENDMENT A1.1 — L3's temperature is fitted OUT OF FOLD, like every other rung
# ---------------------------------------------------------------------------
FAST_SEARCH = DraftSearchConfig(beam_width=2, max_depth=2)
"""Shallow, but NOT depth-1.

Depth 1 would make every one of these tests vacuous: the root is scored
full-width, so at depth 1 a root value is the pinned Charlesworth leaf and does
not depend on the beam prior at all. The prior first bites at the reply ply,
which is where the beam prunes — so depth 2 is the shallowest search whose
values can tell two priors apart, and telling two priors apart is the whole
property under test."""


def _small_corpus(tmp_path: Path) -> list[dict]:
    """Three labeled boards — enough for two grouped folds to be non-trivial."""
    session = LabelingSession(data_dir=tmp_path, labeler_id="ben", session_seed=5)
    session.start()
    for _ in range(12):  # three boards, four picks each
        scenario = session.current_scenario()
        assert scenario is not None
        corners = np.flatnonzero(scenario.legal_settlement_corners)
        settlement = int(corners[0])
        edges = np.flatnonzero(scenario.compute_legal_road_edges(settlement))
        session.submit(settlement_vertex=settlement, road_edge=int(edges[0]))
    session.quit()
    return load_scenarios(tmp_path / "scenarios.jsonl")


class TestOutOfFoldDraftSearchScores:
    """The defect Amendment A1.1 voids the L3 kill verdict over.

    The first cut scored every pre-exam root under ONE beam prior fit on ALL of
    those rows, then minimised the temperature's NLL on the same rows — an
    in-sample calibration compared against three out-of-fold ones, and then read
    as architecture.
    """

    def test_each_row_is_scored_by_a_prior_fit_WITHOUT_its_own_fold(self, tmp_path: Path) -> None:
        rows = _small_corpus(tmp_path)
        k = 2
        scored = out_of_fold_draft_search_scores(rows, config=FAST_SEARCH, iters=50, k=k)
        assert len(scored) == len(rows)

        folds = folds_by_game_seed([int(r["game_seed"]) for r in rows], k)
        assert len(folds) == k  # the fixture really does split

        for held_out in folds:
            train = [rows[i] for i in range(len(rows)) if i not in set(held_out)]
            prior = fit_scorer(train, version="expected", iters=50).scorer
            for i in held_out:
                gen, _ = replay_scenario(rows[i])
                values = root_values(gen, prior.settlement, prior.road, config=FAST_SEARCH)
                vertices = sorted(values)
                expected = np.asarray([values[v] for v in vertices])
                assert scored[i][0] == pytest.approx(expected)
                assert scored[i][1] == vertices.index(int(rows[i]["settlement_vertex"]))

    def test_the_held_out_prior_is_NOT_the_full_corpus_prior(self, tmp_path: Path) -> None:
        """Otherwise the test above would pass against the in-sample defect."""
        rows = _small_corpus(tmp_path)
        scored = out_of_fold_draft_search_scores(rows, config=FAST_SEARCH, iters=50, k=2)
        full = fit_scorer(rows, version="in-sample", iters=50).scorer
        in_sample = []
        for row in rows:
            gen, _ = replay_scenario(row)
            values = root_values(gen, full.settlement, full.road, config=FAST_SEARCH)
            in_sample.append(np.asarray([values[v] for v in sorted(values)]))
        assert any(not np.allclose(a, b) for (a, _), b in zip(scored, in_sample, strict=True))

    def test_it_refuses_an_already_tempered_config(self, tmp_path: Path) -> None:
        """Dividing before the fit fits a correction to a correction."""
        rows = _small_corpus(tmp_path)
        with pytest.raises(FitError, match="UNTEMPERED"):
            out_of_fold_draft_search_scores(
                rows, config=replace(FAST_SEARCH, temperature=1.2), iters=50, k=2
            )

    def test_it_refuses_an_empty_corpus(self) -> None:
        with pytest.raises(FitError, match="empty corpus"):
            out_of_fold_draft_search_scores([], config=FAST_SEARCH)

    def test_the_added_per_fold_REFITS_do_not_read_the_global_RNG(self, tmp_path: Path) -> None:
        """AC5's property, scoped honestly to what this function adds.

        The composite call cannot leave the global RNG untouched and never
        could: replaying a label row constructs a ``ScenarioGenerator``, whose
        ``__init__`` calls ``random.seed``/``np.random.seed``, and that was
        equally true of the in-sample version this replaces. What AC5 protects
        is that no result DEPENDS on that state — the SEARCH's half is pinned
        in ``test_draft_search.py``; this pins the half A1.1 adds, the k
        per-fold refits, by driving them from two different global seeds and
        requiring bit-identical output.
        """
        rows = _small_corpus(tmp_path)
        random.seed(1234)
        np.random.seed(4321)
        first = out_of_fold_draft_search_scores(rows, config=FAST_SEARCH, iters=50, k=2)
        random.seed(99)
        np.random.seed(7)
        second = out_of_fold_draft_search_scores(rows, config=FAST_SEARCH, iters=50, k=2)
        for (a, ta), (b, tb) in zip(first, second, strict=True):
            assert a == pytest.approx(b)
            assert ta == tb


class TestTheProtocolTokenIsDerivedNotAsserted:
    """Both out-of-fold helpers DEGRADE to an in-sample fit when no fold can
    form, and neither returns a signal. A caller hardcoding the out-of-fold
    token would then stamp a grouped-CV protocol over an in-sample calibration
    — the false protocol claim Amendment A1.1 voided the first L3 verdict over.
    ``oof_protocol_for_seeds`` is what the callers derive it from instead."""

    def test_many_boards_get_the_out_of_fold_token(self) -> None:
        assert oof_protocol_for_seeds(list(range(20))) == OOF_PROTOCOL

    def test_one_board_gets_the_in_sample_fallback_token(self) -> None:
        assert oof_protocol_for_seeds([7] * 12) == IN_SAMPLE_FALLBACK_PROTOCOL

    def test_the_token_tracks_the_folds_the_helpers_actually_form(self) -> None:
        for seeds, k in (([1, 1, 2, 2], 2), ([5] * 4, 5), ([1, 2, 3], 5)):
            formed = bool(folds_by_game_seed(seeds, k))
            assert (oof_protocol_for_seeds(seeds, k) == OOF_PROTOCOL) is formed


L3_SCREEN = ANALYSIS_DIR / "v4_retro_L3_draft_search.json"


@pytest.mark.skipif(not L3_SCREEN.is_file(), reason="no committed L3 screen")
class TestTheCommittedL3ScreenIsCalibratedOutOfFold:
    def test_its_temperature_protocol_is_the_grouped_CV_token(self) -> None:
        fit = json.loads(L3_SCREEN.read_text())["fit"]
        protocol = str(fit["temperature_fit"]["protocol"])
        assert protocol.startswith("grouped_cv_out_of_fold_on_game_seed")
        assert "in_sample" not in protocol
        assert fit["temperature_protocol"] == "grouped_cv_out_of_fold_on_game_seed"

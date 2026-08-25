"""D2 fit: replay exclusion, duplicate refusal, determinism, null road baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from catan_rl.labeling.session import LabelingSession
from catan_rl.labeling.store import load_scenarios
from catan_rl.setup_phase.fit import (
    ROAD_NULL_FEATURE,
    FitError,
    _seed_folds,
    build_examples,
    fit_scorer,
    settlement_grades,
    training_rows,
)
from catan_rl.setup_phase.scorer import (
    DRAFT_SEARCH_ARTIFACT_VERSION,
    DraftSearchArtifactError,
    ScorerOverwriteError,
    load_weights,
    save_weights,
)
from catan_rl.setup_phase.scorer_features import (
    PILOT_FEATURE_NAMES,
    SETTLEMENT_FEATURE_NAMES,
    V4_SETTLEMENT_FEATURE_NAMES,
)


def _legal_pair(scenario, *, nth: int = 0) -> tuple[int, int]:
    corners = np.flatnonzero(scenario.legal_settlement_corners)
    settlement = int(corners[min(nth, len(corners) - 1)])
    edges = np.flatnonzero(scenario.compute_legal_road_edges(settlement))
    return settlement, int(edges[0])


@pytest.fixture()
def corpus(tmp_path: Path) -> list[dict]:
    """Two labeled boards plus a full replay of the first."""
    first = LabelingSession(data_dir=tmp_path, labeler_id="ben", session_seed=5)
    first.start()
    for _ in range(8):  # two boards
        scenario = first.current_scenario()
        assert scenario is not None
        pick = _legal_pair(scenario)
        first.submit(settlement_vertex=pick[0], road_edge=pick[1])
    first.quit()

    replay = LabelingSession(
        data_dir=tmp_path, labeler_id="ben", replay_of_session=first.session_id
    )
    replay.start()
    while (scenario := replay.current_scenario()) is not None:
        pick = _legal_pair(scenario, nth=1)
        replay.submit(settlement_vertex=pick[0], road_edge=pick[1])
    replay.quit()
    return load_scenarios(tmp_path / "scenarios.jsonl")


class TestReplayExclusion:
    def test_replay_rows_excluded_by_identity_not_by_count(self, corpus: list[dict]) -> None:
        kept = training_rows(corpus)
        replay_ids = {r["scenario_id"] for r in corpus if r["replay_of"] is not None}
        assert replay_ids  # the fixture really did replay
        assert {r["scenario_id"] for r in kept}.isdisjoint(replay_ids)
        assert {r["scenario_id"] for r in kept} == {
            r["scenario_id"] for r in corpus if r["replay_of"] is None
        }

    def test_fit_never_sees_a_replay_row(self, corpus: list[dict]) -> None:
        examples = build_examples(training_rows(corpus))
        replay_ids = {r["scenario_id"] for r in corpus if r["replay_of"] is not None}
        assert {ex.scenario_id for ex in examples}.isdisjoint(replay_ids)


class TestDuplicateGuard:
    def _dupe(self, corpus: list[dict]) -> list[dict]:
        legacy = dict(corpus[0])
        legacy["scenario_id"] = "legacy-dupe"
        legacy["replay_of"] = None
        legacy["labeled_at"] = "2099-01-01T00:00:00Z"
        return [*corpus, legacy]

    def test_unannotated_duplicate_is_refused(self, corpus: list[dict]) -> None:
        with pytest.raises(FitError, match="two NON-replay rows"):
            training_rows(self._dupe(corpus))

    def test_first_labeled_policy_keeps_the_earlier_row(self, corpus: list[dict]) -> None:
        kept = training_rows(self._dupe(corpus), duplicate_policy="first-labeled")
        ids = {r["scenario_id"] for r in kept}
        assert "legacy-dupe" not in ids
        assert corpus[0]["scenario_id"] in ids

    def test_unknown_policy_rejected(self, corpus: list[dict]) -> None:
        with pytest.raises(FitError, match="duplicate_policy"):
            training_rows(corpus, duplicate_policy="whatever")


class TestFit:
    def test_deterministic_given_rows_and_seed(self, corpus: list[dict]) -> None:
        a = fit_scorer(corpus, version="t", seed=3, iters=50)
        b = fit_scorer(corpus, version="t", seed=3, iters=50)
        assert np.allclose(a.scorer.settlement.weights, b.scorer.settlement.weights)
        assert np.allclose(a.scorer.road.weights, b.scorer.road.weights)
        c = fit_scorer(corpus, version="t", seed=4, iters=50)
        assert not np.allclose(a.scorer.settlement.weights, c.scorer.settlement.weights)

    def test_reports_the_road_null_baseline_rather_than_asserting_the_rule(
        self, corpus: list[dict]
    ) -> None:
        result = fit_scorer(corpus, version="t", seed=0, iters=200)
        null = result.metrics["road_null_baseline"]
        assert null["feature"] == ROAD_NULL_FEATURE
        assert "agreement" in null and "beaten_by_fit" in null
        # The null is REPORTED, never enforced: a fit that loses to it is a
        # finding, so nothing here may assert beaten_by_fit is True.
        assert isinstance(null["beaten_by_fit"], bool)

    def test_the_null_comparison_is_out_of_sample_and_grouped_by_board(
        self, corpus: list[dict]
    ) -> None:
        """A 3-feature model nests the 1-feature null, so IN-SAMPLE it can
        hardly lose — that comparison is arithmetic, not evidence.

        The fold numbers are recorded in provenance so the reported verdict can
        be re-derived rather than trusted, and folds are grouped by
        ``game_seed`` because the four picks of one board share a layout.
        """
        result = fit_scorer(corpus, version="t", seed=0, iters=100)
        null = result.metrics["road_null_baseline"]
        assert null["evaluation"] == "out_of_sample_kfold_grouped_by_game_seed"
        assert null["k"] == len({r["game_seed"] for r in corpus if r["replay_of"] is None})
        assert len(null["folds"]) == null["k"]
        held_out_seeds = [s for f in null["folds"] for s in f["game_seeds_held_out"]]
        assert len(held_out_seeds) == len(set(held_out_seeds))  # no board in two folds
        assert sum(f["n_held_out"] for f in null["folds"]) == result.metrics["n_labels"]
        for fold in null["folds"]:
            assert fold["n_train"] + fold["n_held_out"] == result.metrics["n_labels"]
        # ``beaten_by_fit`` keys on the NLL both heads optimise; the top-1 read
        # is reported next to it, not instead of it.
        assert null["beaten_by_fit"] is (null["nll"] < null["null_nll"])
        assert null["beaten_by_fit_top1"] is (null["agreement"] > null["null_agreement"])
        # The in-sample numbers survive as a separate, clearly-labelled block.
        assert set(null["in_sample"]) == {
            "road_nll",
            "null_nll",
            "road_agreement",
            "null_agreement",
        }

    def test_a_single_board_corpus_says_the_comparison_is_in_sample(
        self, corpus: list[dict]
    ) -> None:
        one_board = [r for r in corpus if r["game_seed"] == corpus[0]["game_seed"]]
        result = fit_scorer(one_board, version="t", seed=0, iters=50)
        null = result.metrics["road_null_baseline"]
        assert null["evaluation"] == "in_sample_only"
        assert null["k"] == 0 and null["folds"] == []
        assert "smoke test" in null["why"]

    def test_metrics_break_out_by_draft_position(self, corpus: list[dict]) -> None:
        result = fit_scorer(corpus, version="t", seed=0, iters=50)
        by_pos = result.metrics["settlement"]["by_position"]
        assert set(by_pos) == {"1", "2", "3", "4"}
        assert sum(v["n"] for v in by_pos.values()) == result.metrics["n_labels"]

    def test_pilot_subset_fits_only_its_own_columns(self, corpus: list[dict]) -> None:
        result = fit_scorer(
            corpus,
            version="t",
            seed=0,
            iters=50,
            settlement_feature_subset=list(PILOT_FEATURE_NAMES),
        )
        assert result.scorer.settlement.feature_names == PILOT_FEATURE_NAMES
        assert result.scorer.settlement.weights.shape == (len(PILOT_FEATURE_NAMES),)
        # ...and strictly fewer than the full v3 block, or "subset" is a lie.
        assert len(PILOT_FEATURE_NAMES) < len(SETTLEMENT_FEATURE_NAMES)

    def test_empty_corpus_raises(self) -> None:
        with pytest.raises(FitError, match="no non-replay"):
            fit_scorer([], version="t")

    def test_artifact_round_trips(self, corpus: list[dict], tmp_path: Path) -> None:
        result = fit_scorer(corpus, version="v1", seed=0, iters=50)
        path = tmp_path / "weights.json"
        save_weights(result.scorer, path)
        loaded = load_weights(path)
        assert loaded.version == "v1"
        assert np.allclose(loaded.settlement.weights, result.scorer.settlement.weights)
        assert loaded.provenance["fit_metrics"]["n_labels"] == result.metrics["n_labels"]

    def test_a_same_version_refit_refuses_to_overwrite(
        self, corpus: list[dict], tmp_path: Path
    ) -> None:
        """D6: "each refit bumps the artifact version".

        A label row stamps the ``scorer_version`` it was graded under, and D4
        reports agreement "against the scorer version live at label time". An
        artifact that changes its weights while keeping its version silently
        rewrites what every already-labeled pick was graded by, and the exam
        goes on quoting a stamp that no longer identifies anything. So the SAVE
        refuses rather than the reader having to notice.
        """
        path = tmp_path / "weights.json"
        first = fit_scorer(corpus, version="v1", seed=0, iters=50)
        save_weights(first.scorer, path)

        # A different fit (different seed -> different weights), same version.
        second = fit_scorer(corpus, version="v1", seed=7, iters=200)
        assert not np.allclose(second.scorer.settlement.weights, first.scorer.settlement.weights)
        with pytest.raises(ScorerOverwriteError, match="bump the artifact version"):
            save_weights(second.scorer, path)
        # ...and the file on disk is untouched by the refusal.
        assert np.allclose(load_weights(path).settlement.weights, first.scorer.settlement.weights)

    def test_the_overwrite_escape_hatch_and_the_identical_re_save_both_pass(
        self, corpus: list[dict], tmp_path: Path
    ) -> None:
        """Two paths the guard must NOT block.

        Re-saving the same weights under the same version is a deterministic
        re-run, not a refit — only ``provenance`` (``fit_date``, ``git_sha``)
        differs, and that is why the comparison is on the model payload rather
        than on the file. And ``--overwrite`` is the deliberate escape hatch,
        recorded in provenance by the CLI.
        """
        path = tmp_path / "weights.json"
        first = fit_scorer(corpus, version="v1", seed=0, iters=50)
        save_weights(first.scorer, path)

        identical = fit_scorer(corpus, version="v1", seed=0, iters=50)
        save_weights(identical.scorer, path)  # same weights, same version: allowed

        different = fit_scorer(corpus, version="v1", seed=7, iters=200)
        save_weights(different.scorer, path, overwrite=True)
        assert np.allclose(
            load_weights(path).settlement.weights, different.scorer.settlement.weights
        )

        # A version BUMP is the sanctioned route, and needs no flag.
        bumped = fit_scorer(corpus, version="v2", seed=11, iters=200)
        save_weights(bumped.scorer, path)
        assert load_weights(path).version == "v2"

    def test_scored_vertices_mask_the_illegal_ones(self, corpus: list[dict]) -> None:
        """Advanced past draft position 1 on purpose.

        At position 1 all 54 vertices are legal, so ``~legal`` selects nothing
        and the ``isneginf`` assertion below describes an empty array — the test
        passed without ever exercising the mask.
        """
        from catan_rl.labeling.scenario_gen import ScenarioGenerator

        result = fit_scorer(corpus, version="v1", seed=0, iters=50)
        gen = ScenarioGenerator(seed=5)
        first = gen.current()
        assert first is not None
        pick = _legal_pair(first)
        gen.apply(pick[0], pick[1])
        scenario = gen.current()
        assert scenario is not None and scenario.draft_position == 2

        illegal = np.flatnonzero(~scenario.legal_settlement_corners)
        assert illegal.size > 0, "fixture invariant: position 2 must forbid some vertices"
        scores = result.scorer.score_vertices(
            gen._board,
            scenario.prior_picks,
            int(scenario.acting_player_idx),
            scenario.legal_settlement_corners,
        )
        assert np.all(np.isfinite(scores[scenario.legal_settlement_corners]))
        assert np.all(np.isneginf(scores[illegal]))


class TestSeedFoldsRefusesNonPositiveK:
    """V4-D2 rider: ``_seed_folds`` used to die with ``ZeroDivisionError``.

    ``n_folds = min(k, len(seeds))`` is <= 0 for any non-positive ``k``, and the
    round-robin deal then evaluates ``folds[position % 0]``. The exception named
    an arithmetic accident rather than the argument that caused it, which is the
    difference between "the fit is broken" and "you asked for zero folds".
    """

    @pytest.mark.parametrize("k", [0, -1, -5])
    def test_non_positive_k_is_a_named_refusal(self, corpus: list[dict], k: int) -> None:
        examples = build_examples(training_rows(corpus))
        with pytest.raises(FitError, match="k must be a positive number of folds"):
            _seed_folds(examples, k)

    def test_positive_k_still_folds(self, corpus: list[dict]) -> None:
        examples = build_examples(training_rows(corpus))
        assert _seed_folds(examples, 2)


class TestSettlementGroupedCV:
    """V4-D2 rider: the settlement head gains the road head's out-of-sample report.

    The selection headline for the whole V4 ladder is grouped-CV NLL. Before
    this rider the settlement head reported an IN-SAMPLE NLL only, which cannot
    select features at all: every rung of the ladder adds columns, and in-sample
    NLL falls when columns are added whether or not they carry signal.
    """

    def test_report_exists_and_is_grouped_out_of_sample(self, corpus: list[dict]) -> None:
        result = fit_scorer(corpus, version="t", seed=0, iters=100)
        cv = result.metrics["settlement_cv"]
        assert cv["evaluation"] == "out_of_sample_kfold_grouped_by_game_seed"
        assert cv["k"] == len({r["game_seed"] for r in corpus if r["replay_of"] is None})
        held_out_seeds = [s for f in cv["folds"] for s in f["game_seeds_held_out"]]
        assert len(held_out_seeds) == len(set(held_out_seeds))  # no board in two folds
        assert sum(f["n_held_out"] for f in cv["folds"]) == result.metrics["n_labels"]

    def test_the_in_sample_number_is_carried_so_the_optimism_gap_is_readable(
        self, corpus: list[dict]
    ) -> None:
        result = fit_scorer(corpus, version="t", seed=0, iters=100)
        cv = result.metrics["settlement_cv"]
        assert cv["in_sample"]["nll"] == result.metrics["settlement"]["nll"]
        assert cv["optimism_nll"] == pytest.approx(cv["nll"] - cv["in_sample"]["nll"])

    def test_road_null_report_shape_is_unchanged_by_the_shared_helper(
        self, corpus: list[dict]
    ) -> None:
        """The two heads now share fold machinery; the road report must not move.

        ``road_null_baseline`` is read by the AC3 continuity numbers and by the
        existing tests above, so the refactor is only safe if its keys — and the
        per-fold rows — keep their exact shape.
        """
        result = fit_scorer(corpus, version="t", seed=0, iters=100)
        null = result.metrics["road_null_baseline"]
        assert set(null["folds"][0]) == {
            "fold",
            "n_train",
            "n_held_out",
            "game_seeds_held_out",
            "road_nll",
            "null_nll",
            "road_agreement",
            "null_agreement",
        }


class TestSettlementDesignSelection:
    """``v4`` is a SECOND named design, not a ``FEATURE_VERSION`` bump.

    V4-D3 AS WRITTEN said the feature version bumps once L2 or L3 wins
    selection, L2 DID win, and this implementation did not bump it — the
    deviation was real and is legalized going forward by Amendment A1.2
    (2026-08-25), not spec-conformant when written. The practical stake in
    keeping the tag put is that bumping it would stop the shipped v1 artifact
    loading and make the 44.8% clear-bar result unreproducible at HEAD.
    """

    def test_v3_is_the_default_everywhere(self, corpus: list[dict]) -> None:
        default = build_examples(training_rows(corpus))
        explicit = build_examples(training_rows(corpus), design="v3")
        assert default[0].settlement_x.shape == explicit[0].settlement_x.shape
        assert default[0].settlement_x.shape[1] == len(SETTLEMENT_FEATURE_NAMES) == 16

    def test_v4_widens_the_block_by_the_seven_new_columns(self, corpus: list[dict]) -> None:
        v4 = build_examples(training_rows(corpus), design="v4")
        assert v4[0].settlement_x.shape[1] == len(V4_SETTLEMENT_FEATURE_NAMES) == 23

    def test_the_v4_block_starts_with_the_v3_block(self, corpus: list[dict]) -> None:
        rows = training_rows(corpus)
        v3 = build_examples(rows, design="v3")
        v4 = build_examples(rows, design="v4")
        for a, b in zip(v3, v4, strict=True):
            assert np.array_equal(a.settlement_x, b.settlement_x[:, :16])

    def test_the_fit_records_which_design_it_used(self, corpus: list[dict]) -> None:
        result = fit_scorer(corpus, version="t", seed=0, iters=20, design="v4")
        assert result.metrics["settlement_design"] == "v4"
        assert result.metrics["n_settlement_features"] == 23
        assert tuple(result.scorer.settlement.feature_names) == V4_SETTLEMENT_FEATURE_NAMES

    def test_an_unknown_design_is_refused(self, corpus: list[dict]) -> None:
        with pytest.raises(FitError, match="unknown settlement design"):
            build_examples(training_rows(corpus), design="v9")


class TestStaticGradingRefusesADraftSearchBeamPrior:
    """SHOULD-FIX (a). ``v2d``'s weights ORDER the beam; they are not the model
    the exam grades, which is the backed-up Charlesworth leaf."""

    def test_settlement_grades_raises(self, corpus: list[dict]) -> None:
        kept = training_rows(corpus)
        scorer = fit_scorer(kept, version=DRAFT_SEARCH_ARTIFACT_VERSION, iters=50)
        with pytest.raises(DraftSearchArtifactError, match="beam prior"):
            settlement_grades(scorer.scorer, kept)

    def test_score_vertices_for_raises(self, corpus: list[dict]) -> None:
        from catan_rl.setup_phase.fit import context_for_row

        kept = training_rows(corpus)
        scorer = fit_scorer(kept, version=DRAFT_SEARCH_ARTIFACT_VERSION, iters=50)
        ctx, _scenario = context_for_row(kept[0])
        with pytest.raises(DraftSearchArtifactError, match="beam prior"):
            scorer.scorer.score_vertices_for(ctx)

    def test_a_STATIC_artifact_is_unaffected(self, corpus: list[dict]) -> None:
        kept = training_rows(corpus)
        scorer = fit_scorer(kept, version="v2", iters=50)
        assert scorer.scorer.is_draft_search_prior is False
        assert len(settlement_grades(scorer.scorer, kept)) == len(kept)

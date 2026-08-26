"""V4-D3 Tier 1 selection: rank retrospective screens, name ONE primary."""

from __future__ import annotations

import pytest

from catan_rl.setup_phase.selection import (
    KILL_METRIC,
    SELECTION_METRIC,
    TIEBREAK,
    SelectionError,
    family_decision,
    killed,
    rank_candidates,
)


def _report(
    delta: float,
    *,
    gate_eligible: bool = False,
    picks_2_4_delta: float | None = None,
    gate_subset: str = "all_fresh_picks",
    n_gate_picks: int = 279,
) -> dict:
    """A retrospective report, with the two metrics kept SEPARATE.

    ``delta`` is the OVERALL paired delta (the SELECTION metric) and
    ``picks_2_4_delta`` is V4-D4's KILL metric. They default to agreeing —
    which is what the real screens measured — but the fixture can pull them
    apart, because the whole point of the distinction is that it can happen.
    """
    kill_delta = delta if picks_2_4_delta is None else picks_2_4_delta
    return {
        "gate_eligible": gate_eligible,
        "gate_subset": gate_subset,
        "n_gate_picks": n_gate_picks,
        "overall": {"paired": {"delta": delta, "ci_lower": delta - 1.0, "ci_upper": delta + 1.0}},
        "picks_2_4": {"paired": {"delta": kill_delta}},
        "kill_bar": {
            "metric": "picks_2_4_paired_log_probability",
            "delta_gt_0": kill_delta > 0.0,
        },
    }


def _cand(name: str, rung: int, params: int, delta: float, **kw) -> dict:
    return {
        "name": name,
        "ladder_rung": rung,
        "n_parameters": params,
        "report": _report(delta, **kw),
    }


class TestKill:
    def test_a_non_positive_delta_on_leaked_data_is_a_kill(self) -> None:
        """Leakage biases toward PASSING, so failing anyway is trustworthy."""
        assert killed(_report(-0.1)) is True
        assert killed(_report(0.0)) is True
        assert killed(_report(0.05)) is False

    def test_the_kill_reads_PICKS_2_4_not_the_overall_delta(self) -> None:
        """V4-D4 names "picks-2-4 paired log-prob" and says the metric is
        UNCHANGED. The overall delta is the SELECTION metric and a different
        subset; applying it under the kill's name is the substitution
        pre-registration exists to prevent, even when the two agree."""
        assert killed(_report(0.5, picks_2_4_delta=-0.2)) is True
        assert killed(_report(-0.5, picks_2_4_delta=0.2)) is False
        assert KILL_METRIC != SELECTION_METRIC

    def test_a_report_without_the_kill_bar_block_is_refused(self) -> None:
        report = _report(0.5)
        del report["kill_bar"]
        with pytest.raises(SelectionError, match=r"kill_bar\.delta_gt_0"):
            killed(report)


class TestRanking:
    def test_best_delta_first(self) -> None:
        ranked = rank_candidates(
            [_cand("L1", 1, 15, 0.10), _cand("L2", 2, 22, 0.30), _cand("L3", 3, 22, 0.20)]
        )
        assert [r["name"] for r in ranked] == ["L2", "L3", "L1"]
        assert [r["rank"] for r in ranked] == [1, 2, 3]

    def test_a_tie_goes_to_the_simpler_then_the_cheaper_rung(self) -> None:
        ranked = rank_candidates(
            [_cand("L3", 3, 22, 0.20), _cand("L2", 2, 22, 0.20), _cand("L1", 1, 15, 0.20)]
        )
        assert [r["name"] for r in ranked] == ["L1", "L2", "L3"]
        assert TIEBREAK == "fewest_fitted_parameters_then_ladder_order"

    def test_a_gate_eligible_report_is_refused(self) -> None:
        """Selection is Tier 1's job. Ranking a gate-eligible report here would
        spend the deciding exam on a choice the cheap tier is meant to make."""
        with pytest.raises(SelectionError, match="GATE-ELIGIBLE"):
            rank_candidates([_cand("L1", 1, 15, 0.1, gate_eligible=True)])

    def test_a_report_with_no_paired_block_is_refused(self) -> None:
        with pytest.raises(SelectionError, match="no overall paired block"):
            rank_candidates(
                [
                    {
                        "name": "x",
                        "ladder_rung": 1,
                        "n_parameters": 1,
                        "report": {"gate_eligible": False, "overall": {}},
                    }
                ]
            )

    def test_a_malformed_entry_names_the_missing_key(self) -> None:
        with pytest.raises(SelectionError, match="missing 'n_parameters'"):
            rank_candidates([{"name": "x", "ladder_rung": 1, "report": _report(0.1)}])

    def test_an_empty_family_is_refused(self) -> None:
        with pytest.raises(SelectionError, match="no candidates"):
            rank_candidates([])


class TestFamilyDecision:
    def test_exactly_one_primary_is_named(self) -> None:
        record = family_decision(
            [_cand("L1", 1, 15, 0.10), _cand("L2", 2, 22, 0.30), _cand("L3", 3, 22, -0.05)]
        )
        assert record["primary"] == "L2"
        assert record["all_killed"] is False
        assert len(record["candidates"]) == 3  # every rung is LISTED, not only the winner
        assert record["selection_metric"] == SELECTION_METRIC

    def test_a_killed_candidate_can_never_be_the_primary(self) -> None:
        record = family_decision([_cand("L1", 1, 15, -0.10), _cand("L2", 2, 22, -0.01)])
        assert record["primary"] is None
        assert record["all_killed"] is True
        # ...and the ranking is still published, so "all killed" is checkable.
        assert [c["name"] for c in record["candidates"]] == ["L2", "L1"]

    def test_the_record_is_never_gate_eligible(self) -> None:
        record = family_decision([_cand("L1", 1, 15, 0.10)])
        assert record["gate_eligible"] is False
        assert record["tier"] == 1
        assert "no number in this record is an exam result" in record["criterion_rationale"]

    def test_an_applied_tiebreak_is_flagged(self) -> None:
        tied = family_decision([_cand("L1", 1, 15, 0.2), _cand("L2", 2, 22, 0.2)])
        assert tied["tiebreak_applied"] is True
        assert tied["primary"] == "L1"
        clear = family_decision([_cand("L1", 1, 15, 0.1), _cand("L2", 2, 22, 0.2)])
        assert clear["tiebreak_applied"] is False


class TestTheGateEligibleGuardFailsClosed:
    """A MISSING ``gate_eligible`` key is not "not gate-eligible".

    Every pre-V4 report predates the field and every pre-V4 report IS
    gate-eligible — ``runs/analysis/d4_exam_v1.json`` has neither the key nor an
    ``exam`` block — so a ``.get(..., False)`` default waved through exactly the
    reports the guard exists to refuse.
    """

    def test_a_report_with_no_gate_eligible_key_is_refused(self) -> None:
        entry = _cand("pre_v4", 1, 15, 0.1)
        del entry["report"]["gate_eligible"]
        with pytest.raises(SelectionError, match="gate_eligible field"):
            rank_candidates([entry])


class TestControlComparison:
    """The kill rule is u500-relative (V4-D4) and stays that way. Whether a rung
    beat the SHIPPED design on data that favours it is a separate reading, and
    it is the one a reader wants first."""

    def test_a_rung_that_loses_to_the_control_is_recorded_as_such(self) -> None:
        decision = family_decision(
            [
                _cand("L0", 0, 16, 14.13),
                _cand("L2", 2, 100, 14.35),
                _cand("L3", 3, 16, 13.53),
            ]
        )
        by_name = {c["name"]: c for c in decision["candidates"]}
        assert by_name["L3"]["beats_control"] is False
        assert by_name["L3"]["delta_vs_control"] == pytest.approx(13.53 - 14.13)
        assert by_name["L2"]["beats_control"] is True
        assert decision["rungs_worse_than_control"] == ["L3"]
        assert decision["control"] == "L0"
        assert decision["primary_beats_control"] is True

    def test_a_family_with_no_control_says_so_rather_than_inventing_one(self) -> None:
        decision = family_decision([_cand("L1", 1, 15, 0.2), _cand("L2", 2, 22, 0.3)])
        assert decision["control"] is None
        assert decision["primary_beats_control"] is None
        assert decision["rungs_worse_than_control"] == []


class TestCandidatesMustHaveSeenTheSamePicks:
    """A ranking is only common-leakage-safe if every arm saw the same picks.

    ``evaluate_gate`` narrows ``gate_subset`` to ``no_reveal_only`` whenever one
    candidate's two D3 arms diverge, and the overall delta is then a mean over
    a REDUCED subset. One rung diverging would rank a ~139-pick delta against
    three 279-pick deltas with nothing in the record to say so.
    """

    def test_a_divergent_rungs_reduced_subset_is_refused(self) -> None:
        entries = [
            _cand("L0", 0, 16, 14.1),
            _cand("L2", 2, 100, 14.3),
        ]
        entries[1]["report"] = _report(14.3, gate_subset="no_reveal_only", n_gate_picks=139)
        with pytest.raises(SelectionError, match="DIFFERENT pick subsets"):
            rank_candidates(entries)

    def test_a_family_that_all_saw_the_same_picks_ranks(self) -> None:
        ranked = rank_candidates([_cand("L0", 0, 16, 14.1), _cand("L2", 2, 100, 14.3)])
        assert [r["name"] for r in ranked] == ["L2", "L0"]


class TestTheDecisionRecordNamesBothMetrics:
    def test_selection_and_kill_are_recorded_separately(self) -> None:
        record = family_decision([_cand("L1", 1, 15, 0.10)])
        assert record["selection_metric"] == SELECTION_METRIC
        assert record["kill_metric"] == KILL_METRIC


class TestTheDecisionRecordsWhichRungsWereReMeasured:
    """``family_decision`` projects an explicit whitelist, so a key the screens
    attach to an entry reaches the record only if it is named here. Without
    ``source`` a reader cannot tell which of the four rungs was re-measured and
    which was read off disk under ``--reuse-existing``."""

    def test_the_source_and_report_timestamp_reach_every_candidate(self) -> None:
        decision = family_decision(
            [
                _cand("L0", 0, 9, 0.1) | {"source": "reused", "report_generated_at": "T0"},
                _cand("L2", 2, 105, 0.3) | {"source": "measured", "report_generated_at": "T1"},
            ]
        )
        by_name = {c["name"]: c for c in decision["candidates"]}
        assert by_name["L0"]["source"] == "reused"
        assert by_name["L0"]["report_generated_at"] == "T0"
        assert by_name["L2"]["source"] == "measured"
        assert by_name["L2"]["report_generated_at"] == "T1"

    def test_an_entry_without_them_reads_null_rather_than_raising(self) -> None:
        """Pre-V4 entries carry neither key; the record says "unknown", which is
        the truth, instead of failing to build."""
        decision = family_decision([_cand("L0", 0, 9, 0.1)])
        assert decision["candidates"][0]["source"] is None
        assert decision["candidates"][0]["report_generated_at"] is None

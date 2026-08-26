"""V4-D3 acceptance criterion 4: the committed artifacts load at HEAD.

Two artifacts, two DISTINCT versions, both tracked in git and both loadable by
the build that is running:

* ``data/setup_phase/scorer_weights_v1.json`` — the shipped STATIC v3-feature
  scorer. It is what the D4 exam (26/58 = 44.8% on the clear bar) was graded
  with, so the exam JSON committed beside it stops being reproducible the
  moment this artifact stops loading. That is the whole reason the v3-graded
  exam JSON is committed BEFORE any ``FEATURE_VERSION`` bump.
* ``data/setup_phase/scorer_weights_v2.json`` — the frozen V4 primary, a POOLED
  per-position head. Different kind, different loader, different version stamp.

The two loaders are deliberately not interchangeable, and the test says so:
loading a pooled head through the static path would score every draft position
with whichever weight vector happened to be first.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from catan_rl.setup_phase.gate import (
    RELATIONAL_WEIGHT_NAMES,
    RELATIONAL_WEIGHTS_FROM_CANDIDATE,
    _relational_weights_status,
)
from catan_rl.setup_phase.pooled_fit import (
    POOLED_ARTIFACT_KIND,
    POSITIONS,
    STATIC_ARTIFACT_KIND,
    load_artifact,
    load_pooled_weights,
    pooled_from_dict,
)
from catan_rl.setup_phase.scorer import (
    ScorerVersionError,
    ScorerWeights,
    SetupScorer,
    load_weights,
    save_weights,
)
from catan_rl.setup_phase.scorer_features import (
    FEATURE_VERSION,
    SETTLEMENT_FEATURE_NAMES,
)

ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "data" / "setup_phase"
STATIC_V1 = ARTIFACT_DIR / "scorer_weights_v1.json"
POOLED_V2 = ARTIFACT_DIR / "scorer_weights_v2.json"


@pytest.mark.skipif(not STATIC_V1.is_file(), reason="v1 artifact not present in this checkout")
class TestStaticV1:
    def test_it_loads_at_head(self) -> None:
        scorer = load_weights(STATIC_V1)
        assert scorer.version == "v1"
        assert scorer.settlement.feature_version == FEATURE_VERSION

    def test_the_d4_exam_json_names_the_version_it_was_graded_with(self) -> None:
        exam = Path(__file__).resolve().parents[3] / "runs" / "analysis" / "d4_exam_v1.json"
        if not exam.is_file():
            pytest.skip("d4_exam_v1.json not present in this checkout")
        payload = json.loads(exam.read_text())
        assert "v1" in payload["relational_weights"]


@pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen in this checkout")
class TestPooledV2:
    def test_it_loads_at_head_with_a_distinct_version(self) -> None:
        _weights, payload = load_pooled_weights(POOLED_V2)
        assert payload["version"] == "v2" != "v1"
        assert payload["kind"] == POOLED_ARTIFACT_KIND
        assert payload["feature_version"] == FEATURE_VERSION

    def test_every_draft_position_yields_a_usable_head(self) -> None:
        weights, _payload = load_pooled_weights(POOLED_V2)
        for pos in POSITIONS:
            head = weights.for_position(pos)
            assert head.feature_names == weights.feature_names

    def test_it_records_that_tier_2_has_not_certified_it(self) -> None:
        """A frozen artifact is not a passed one. The provenance says so in
        words, because a version stamp alone reads like an endorsement."""
        _weights, payload = load_pooled_weights(POOLED_V2)
        assert "NOT RUN" in payload["provenance"]["tier_2_status"]
        assert payload["provenance"]["corpus"] == "pre-exam"


class TestTheLoadersAreNotInterchangeable:
    def test_a_static_payload_is_refused_by_the_pooled_loader(self) -> None:
        with pytest.raises(ScorerVersionError, match="is not 'pooled_per_position'"):
            pooled_from_dict({"kind": "static", "settlement": {}})

    @pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen in this checkout")
    def test_a_pooled_payload_is_refused_by_the_static_loader(self) -> None:
        with pytest.raises((KeyError, ValueError)):
            load_weights(POOLED_V2)


class TestTheDesignIsValidatedOnLOAD:
    """``feature_version`` alone does not identify the arithmetic.

    V4-D3 AS WRITTEN said ``FEATURE_VERSION`` bumps once L2 or L3 wins
    selection, L2 DID win, and this implementation did not bump it: the
    deviation was real and is legalized only going forward, by Amendment A1.2
    (2026-08-25), which makes ``FEATURE_VERSION`` the BASE-DESIGN tag and has
    each artifact name its own settlement design. So the v4 columns ship as a
    SECOND NAMED DESIGN under the same ``feature_version``. Without a check on
    the design itself, changing the arithmetic of any v4 column would let the
    frozen primary load silently against a different design — the exact defect
    the version refusal exists to prevent.
    """

    def _payload(self, **over: object) -> dict:
        base = {
            "kind": POOLED_ARTIFACT_KIND,
            "version": "v2",
            "feature_version": FEATURE_VERSION,
            "settlement_design": "v4",
            "settlement": {
                "feature_names": ["pips_wood"],
                "shared": [0.0],
                "deviations": {str(p): [0.0] for p in POSITIONS},
                "mean": [0.0],
                "scale": [1.0],
                "temperature": 1.0,
            },
        }
        return base | dict(over)

    def test_a_known_design_with_known_columns_loads(self) -> None:
        assert pooled_from_dict(self._payload()).feature_names == ("pips_wood",)

    def test_an_unknown_design_name_is_refused(self) -> None:
        with pytest.raises(ScorerVersionError, match="does not define"):
            pooled_from_dict(self._payload(settlement_design="v9"))

    def test_a_column_the_named_design_does_not_contain_is_refused(self) -> None:
        payload = self._payload()
        payload["settlement"]["feature_names"] = ["a_column_no_design_defines"]
        with pytest.raises(ScorerVersionError, match="absent from settlement_design"):
            pooled_from_dict(payload)


class TestTheFrozenPrimaryIsREACHABLEByTheToolsTierTwoNeeds:
    """A freeze no session can stamp and no CLI can grade delivers nothing.

    L2 won selection, so the frozen primary is a POOLED artifact — and both
    tools the deciding exam runs on address it through the same
    ``--scorer-weights`` / ``--scorer VERSION=PATH`` flags that previously
    accepted only a ``SetupScorer``. :func:`load_artifact` is the one place
    that opens either kind and says which it got.
    """

    @pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen in this checkout")
    def test_the_pooled_primary_loads_through_the_shared_loader(self) -> None:
        artifact = load_artifact(POOLED_V2)
        assert artifact.kind == POOLED_ARTIFACT_KIND
        assert artifact.is_pooled is True
        assert artifact.version == "v2"
        # The version stamp is the whole reason ``--no-reveal`` demands an
        # artifact: without it the control picks are invisible to the D4 gate.
        assert artifact.version

    @pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen in this checkout")
    def test_the_grading_design_is_WIDER_than_the_scored_columns(self) -> None:
        """The pooled fit drops columns, so the block a grader must BUILD is
        wider than the block it scores with. Guessing the design from the
        weights would silently mis-order the matrix."""
        artifact = load_artifact(POOLED_V2)
        assert artifact.pooled is not None
        design = artifact.design_columns()
        assert set(artifact.pooled.feature_names) < set(design)
        assert artifact.settlement_design_name() == "v4"

    @pytest.mark.skipif(not POOLED_V2.is_file(), reason="v2 primary not frozen in this checkout")
    def test_a_pooled_artifact_publishes_its_shared_component_WITH_a_caveat(
        self,
    ) -> None:
        weights, note = load_artifact(POOLED_V2).published_weights()
        assert weights
        assert note is not None and "POOLED component" in note

    def test_a_pooled_payload_with_no_recorded_design_refuses_to_guess(
        self, tmp_path: Path
    ) -> None:
        payload = {
            "kind": POOLED_ARTIFACT_KIND,
            "version": "vX",
            "feature_version": FEATURE_VERSION,
            "settlement_design": "v3",
            "settlement": {
                "feature_names": ["pips_wood"],
                "shared": [0.0],
                "deviations": {str(p): [0.0] for p in POSITIONS},
                "mean": [0.0],
                "scale": [1.0],
                "temperature": 1.0,
            },
        }
        path = tmp_path / "no_provenance.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ScorerVersionError, match="settlement_design"):
            load_artifact(path).design_columns()

    @pytest.mark.skipif(not STATIC_V1.is_file(), reason="v1 artifact not present in this checkout")
    def test_a_static_artifact_publishes_its_ONE_weight_vector_unannotated(self) -> None:
        """A static primary grades every pick with a single weight vector, so
        an empty publication made the exam report say ``unpublished_no_source``
        about numbers that had in fact graded every pick.

        The status is ``published_by_candidate`` and not ``read_from_fitted_scorer``:
        the artifact hands its numbers to the gate as the EXPLICIT candidate
        publication, which is exactly what that status names.
        """
        weights, note = load_artifact(STATIC_V1).published_weights()
        assert note is None
        scorer = load_weights(STATIC_V1)
        assert set(weights) == set(scorer.settlement.feature_names)
        assert weights
        relational = {k: v for k, v in weights.items() if k in RELATIONAL_WEIGHT_NAMES}
        assert relational, "the v1 design carries whitelisted relational columns"
        assert (
            _relational_weights_status(None, weights, relational)
            == RELATIONAL_WEIGHTS_FROM_CANDIDATE
        )

    @pytest.mark.skipif(not STATIC_V1.is_file(), reason="v1 artifact not present in this checkout")
    def test_the_static_artifact_loads_through_the_same_loader(self) -> None:
        artifact = load_artifact(STATIC_V1)
        assert artifact.kind == STATIC_ARTIFACT_KIND
        assert artifact.is_pooled is False
        assert artifact.static is not None
        assert artifact.design_columns() == SETTLEMENT_FEATURE_NAMES

    def test_an_unknown_artifact_kind_is_refused_by_name(self, tmp_path: Path) -> None:
        path = tmp_path / "weird.json"
        path.write_text(json.dumps({"kind": "quantum", "version": "v9"}))
        with pytest.raises(ScorerVersionError, match="quantum"):
            load_artifact(path)


class TestTheSTATICArtifactCarriesADesignAxisToo:
    """Amendment A1.2 (2026-08-25) ratifies the design axis: ``FEATURE_VERSION``
    stays the BASE-DESIGN tag and the v4 columns ship as a SECOND NAMED DESIGN
    (V4-D3 as written required the bump once L2 won; the non-bump was a real
    deviation, legalized only going forward). So a ``v3`` stamp now covers two
    different column blocks. ``fit_scorer(..., design="v4")`` is public and would otherwise write
    a 23-column STATIC artifact stamped only ``feature_version: v3`` — which
    ``load_weights`` would accept and score against whatever the build computes.
    That is the exact defect ``FEATURE_VERSION``'s refusal exists to prevent.
    """

    def _scorer(self, names: tuple[str, ...], design: str) -> SetupScorer:
        head = ScorerWeights(
            feature_names=names,
            weights=np.zeros(len(names)),
            mean=np.zeros(len(names)),
            scale=np.ones(len(names)),
        )
        return SetupScorer(
            settlement=head,
            road=head,
            version="vtest",
            provenance={},
            settlement_design=design,
        )

    def test_the_design_round_trips_through_disk(self, tmp_path: Path) -> None:
        path = tmp_path / "w.json"
        save_weights(self._scorer(("pips_wood",), "v4"), path)
        assert json.loads(path.read_text())["settlement_design"] == "v4"
        assert load_weights(path).settlement_design == "v4"

    def test_an_artifact_predating_the_axis_still_loads_as_v3(self, tmp_path: Path) -> None:
        """``scorer_weights_v1.json`` has no such key and must keep loading
        (AC4). Absence means v3, because everything that predates the axis is."""
        path = tmp_path / "old.json"
        payload = self._scorer(("pips_wood",), "v3").to_dict()
        del payload["settlement_design"]
        path.write_text(json.dumps(payload))
        assert load_weights(path).settlement_design == "v3"

    def test_an_unknown_design_name_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "w.json"
        payload = self._scorer(("pips_wood",), "v3").to_dict()
        payload["settlement_design"] = "v9"
        path.write_text(json.dumps(payload))
        with pytest.raises(ScorerVersionError, match="does not define"):
            load_weights(path)

    def test_a_column_the_named_design_does_not_contain_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "w.json"
        # A v4-only column under a v3 stamp: the 23-column-artifact case.
        payload = self._scorer(("grant_wood_and_brick",), "v3").to_dict()
        path.write_text(json.dumps(payload))
        with pytest.raises(ScorerVersionError, match="absent from design"):
            load_weights(path)

    def test_a_v4_column_loads_under_the_v4_design(self, tmp_path: Path) -> None:
        path = tmp_path / "w.json"
        save_weights(self._scorer(("grant_wood_and_brick",), "v4"), path)
        assert load_weights(path).settlement.feature_names == ("grant_wood_and_brick",)


REPO_ROOT = Path(__file__).resolve().parents[3]
FAMILY_DECISION = REPO_ROOT / "runs" / "analysis" / "v4_family_decision.json"


@pytest.mark.skipif(
    not (POOLED_V2.is_file() and FAMILY_DECISION.is_file()),
    reason="frozen primary or family-decision record not present in this checkout",
)
class TestFrozenPrimaryMatchesTheSelectionRecord:
    """The freeze and the selection it claims to implement are two files, and
    nothing currently makes them agree.

    ``provenance.primary`` names a LADDER RUNG (``L2_v4_features``) while
    ``provenance.fit_metrics.candidate`` names the pooled ARCHITECTURE
    (``L1_partially_pooled_per_position``) the rung's head is built from. That
    is pre-existing and NOT a mismatch: the L2 rung fits the v4 design with the
    L1 partially-pooled head. It is documented here rather than "fixed", since
    changing either stamp means refreezing an owner-gated artifact.
    """

    def test_the_freeze_names_the_rung_the_decision_selected(self) -> None:
        provenance = json.loads(POOLED_V2.read_text())["provenance"]
        decision = json.loads(FAMILY_DECISION.read_text())
        assert provenance["primary"] == decision["primary"]

    def test_the_selection_metrics_agree_with_the_named_rungs_report(self) -> None:
        provenance = json.loads(POOLED_V2.read_text())["provenance"]
        decision = json.loads(FAMILY_DECISION.read_text())
        entry = next(c for c in decision["candidates"] if c["name"] == decision["primary"])
        report = json.loads((REPO_ROOT / entry["report_path"]).read_text())

        metrics = provenance["fit_metrics"]
        assert metrics["selection"]["cv_nll"] == report["fit"]["grouped_cv_nll"]
        assert metrics["l2_deviation"] == report["fit"]["l2_deviation"]
        assert metrics["temperature"] == report["fit"]["temperature"]

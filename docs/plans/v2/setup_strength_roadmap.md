# Setup-Phase Strength Roadmap — Analytic Yield, Port-Aware D6, MCTS Decision

**Status**: design draft (single author, senior-review distilled 2026-06-03); implementation gated on the §0 preflight gates. Plan layered on top of v2 Step 3 BC + v2 setup-labeling deliverables.

> **Teacher discontinuity (spec `bc-coverage-and-bank-legality` D2, 2026-07).**
> `agents/heuristic.py` now PLAYS development cards (Knight / YoP / Monopoly /
> Road Builder — measured 85 / 26 / 20 / 19 plays per 20 recorded games; it
> previously played exactly zero). **Caveat on scope:** this is the CANONICAL
> heuristic — `heuristicAIPlayer.move()` opens with `heuristic_play_dev_card`.
> `bc/perturbed_heuristic.WeightNoisedHeuristicAIPlayer.move()` mirrors the
> canonical body WITHOUT that call, so the `weight_noised` BC teacher config
> still plays no dev cards on its own seat (a known gap in D2's
> implementation). The eval rod is the canonical heuristic, so the
> re-baselining below applies in full.
>
> The heuristic is the standing measurement rod, so every "WR vs heuristic"
> threshold in this document now
> denotes a HARDER bar than it did when it was written, and every banked number
> in the v8 lineage was measured against the WEAKER teacher. These thresholds
> were calibrated against a heuristic that could not play a development card and
> require empirical re-baselining before the next promotion decision. Two places
> in this plan are affected specifically: the **`heuristic_v0` NNLS table**
> (§0.2 Table 2) is fitted from heuristic-vs-heuristic END-GAME RESOURCE SHARES,
> which a dev-card-playing teacher shifts, so the fit must be re-run before the
> table is trusted; and **Gate A.4's "not regressed by > 2pp vs the pre-analytic
> run"** compares against a run measured on the weaker rod, so its reference
> point must be re-measured, not its 2pp tolerance adjusted. Do not compare a
> post-D2 WR-vs-heuristic against a pre-D2 one. Every numeric threshold in this
> document is deliberately left UNCHANGED — what changed is the yardstick.

**Provenance**: senior RL research-engineer review of the (removed) v1 Monte-Carlo setup-pretrain plan (v1 MC ancestor) and `docs/plans/v2_setup_labeling.md` (human-label fine-tune). The review's central claim: the v1 MC rollout estimator for setup-phase vertex value is *strictly dominated* by a closed-form expected-pip-yield score now that the chip layout is the verified 18-chip ABC spiral (`src/catan_rl/engine/board.py:34-44`), and the dihedral-aug pipeline silently leaks port information in BC training because `symmetry_tables.py` does not export a port permutation. Phase C is a meta-redirect surfacing the senior's "you may be solving the wrong problem" critique.

---

## 0. Preflight gates (block phase kickoff)

Three checks, run before Phase A starts. Failure routes to the diagnosis ladder rather than continuing.

### 0.1 Chip-layout determinism — **PASSED 2026-06-03**

**Refined claim** (the original "per-hex chip assignment is invariant under board reseeding" wording was overly strong and caught during test authoring). The actual invariant the Phase A analytic scorer needs is:

> Given `(spiral_orientation, desert_hex)`, the per-hex chip assignment is deterministic.

The desert dependence matters because the walker **skips** the desert hex and the chip sequence shifts past it. Two boards that share orientation but place desert at different hexes will have *different* chips at positions past the earliest desert; this is correct walker behavior, not a violation.

What Phase A actually needs: the scorer reads `board.hexTileDict[h].number_token` directly, so per-board chip determinism (a strictly weaker property than per-orientation) is sufficient. The four invariants pinned:
1. `_build_spiral_path(corner, cw)` is RNG-independent.
2. `_walk_chips(path, desert_hex)` is a pure function.
3. Two boards sharing `(orientation, desert_hex)` produce identical per-hex chips.
4. Skipping desert preserves `SPIRAL_CHIP_SEQUENCE` exactly (no permutation).

Pinned in `tests/unit/setup_phase/test_chip_layout_invariance.py` (210 tests, all green).

### 0.2 Champion checkpoint loads under current code — **DEFERRED 2026-06-03**

**Outcome**: no usable champion checkpoint exists.
- `catan_rl_v2/checkpoints/` does not exist.
- `catan_rl/checkpoints/train/` contains only `checkpoint_16162816.pt` (16.16M steps); the `checkpoint_07390040.pt` cited in v1 CLAUDE.md is gone.
- v2 BC pipeline (`scripts/train_bc.py`) is untracked — no v2 BC checkpoint either.

**Decision** (recorded in `MEMORY.md → project_setup_strength_calibration.md`): defer champion-derived calibration. **Phase A.2 ships dual tables**:
- **Table 1**: Charlesworth's published prior (1.0, 1.0, 1.0, 1.1, 0.7) — principled hand prior.
- **Table 2**: heuristic-derived — fit NNLS against v2 heuristic-vs-heuristic end-game resource shares (no model needed).

Both are pickable via the §A.4 ablation. Champion-derived option re-evaluated when v2 PPO produces a competitive checkpoint.

### 0.3 Port-permutation gap audit — **PASSED 2026-06-03**

Confirmed: zero `port_perm` references in `src/catan_rl/augmentation/symmetry_tables.py` or `src/catan_rl/augmentation/dihedral.py` (only match is the word "ported" in a comment). Reviewer's diagnosis holds. Phase B implementation proceeds as scoped.

---

## Phase A — Analytic value rollouts in the setup trainer

**Problem.** The setup-phase trainer (v1 location: the (removed) v1 Monte-Carlo setup-pretrain plan §3, `mc_rollout_collector.py`; v2 location: NOT YET PORTED — this plan ports it) estimates vertex value via Monte Carlo dice rollouts at `n_rollouts=50` per position (the v1 default; the senior cited 20 in review — both are too noisy). With the chip layout deterministic, the first-moment expected pip yield has a closed form and dice variance is unnecessary supervision noise. Reviewer quote: *"the resource weight table is the whole ballgame — get it wrong and you bake a systematic placement bias into every game."*

**Target.** Replace MC with `value(v) = Σ_h ∈ adjacent(v) dots(chip[h]) × resource_weight(res[h])` where `dots(·)` maps the 2..12 token to its pip count (2→1, 3→2, …, 6→5, 7→0, 8→5, …, 12→1) and `resource_weight: dict[str, float]` is a **calibrated** scalar per resource type. Calibration is a real design subtask, not a constant.

**Expected impact.** +0.5 to +1.5% WR vs current self-play champion; setup-training step wall-time ≥ 10× faster than the v1 MC path (Phase 4 budget at `n_positions=10k, n_rollouts=50` was 3-6h; analytic is one closed-form pass per position → seconds).

**Tradeoffs the analytic scorer cannot model.** Yield variance (variance-of-yield matters for risk-of-bust under StackedDice + Karma); robber-threat (Friendly Robber filtered; still relevant once a player crosses 3 visible VP); longest-road skeleton via the 2nd road; port reachability when a settle is 1 road away from a port vertex. The senior conceded the MC estimator was *at best* stumbling onto these second-order effects without modeling them; analytic is strictly better on the first moment.

### A.1 — Analytic scorer module

**File (new)**: `src/catan_rl/setup_phase/analytic_value.py`.

**Surface**:
```python
def vertex_yield(
    board: catanBoard,
    vertex_idx: int,
    resource_weight: Mapping[str, float],
) -> float: ...

def all_vertex_yields(
    board: catanBoard,
    resource_weight: Mapping[str, float],
) -> np.ndarray:  # (54,) float32
    """Vectorized: returns the closed-form score for every vertex on the board."""

def edge_yield_after_settlement(
    board: catanBoard,
    settle_vertex: int,
    edge_idx: int,
    resource_weight: Mapping[str, float],
) -> float:
    """Score the road's downstream settlement option: the *best* vertex
    reachable by extending one more road from the road's far endpoint."""
```

Pip-count table inlined as `_DOTS_BY_TOKEN = {2:1, 3:2, 4:3, 5:4, 6:5, 8:5, 9:4, 10:3, 11:2, 12:1, 7:0, None:0}` (matches `obs_encoder.py:_DOTS_BY_TOKEN`). Single source of truth: import from `obs_encoder.py` rather than re-define.

**Tests** (`tests/unit/setup_phase/test_analytic_value.py`):
- `test_desert_contributes_zero` — vertex adjacent only to desert returns 0.
- `test_pip_sum_matches_hand_computed_fixture` — five hand-computed reference vertices on a fixed-seed board; assert exact equality.
- `test_invariant_under_d6` — for every D6 element `g` (1..11), permuting the board's chips + resources through `g` and re-querying via the analytic scorer at `corner_perm(g)[v]` yields the same score (modulo float ε). **This is the unit-level pin** for symmetry consistency — a precondition for Phase B's port augmentation to be safe.
- `test_known_top_vertex` — on a fixed seed, the analytic top-3 vertices match the hand-computed top-3 list.

### A.1b — Fitted setup SCORER (successor to A.1, spec `setup-scorer-and-blind-reveal`, 2026-08)

**AS BUILT.** `analytic_value.py` stays exactly what it is — a closed-form pip
scorer, and now also the PINNED base the relational features are computed
against (see below). The learned successor is:

| File | Role |
|---|---|
| `src/catan_rl/setup_phase/scorer_features.py` | D1's 16 settlement features + 3 road features (`FEATURE_VERSION` **v3**); `SetupContext` |
| `src/catan_rl/setup_phase/scorer.py` | `ScorerWeights` / `SetupScorer`, `score_vertices` / `score_edges`, `load_weights` |
| `src/catan_rl/setup_phase/fit.py` | masked-softmax NLL fit, replay exclusion, the road NULL baseline (5-fold, out of sample) |
| `src/catan_rl/labeling/dedup.py` | the shared replay/duplicate policy the fit and the BC shard converter both read |
| `src/catan_rl/setup_phase/gate.py` | D4 **v2** exam vs u500 (paired mean log-prob primary), clarity bars, calibration, kill bar, gating anchoring control |
| `src/catan_rl/setup_phase/wr_probe.py` | D5 forced-opening ΔWR probe driver |
| `scripts/fit_setup_scorer.py` | → `data/setup_phase/scorer_weights_v1.json` |
| `scripts/eval_scorer_vs_u500.py` | D4 gate CLI (arbitrary label subsets, NOT shard manifests) |
| `scripts/run_forced_opening_probe.py` | D5 probe CLI (machine time; not run in the build slice) |
| `scripts/report_label_consistency.py` | D0 labeler-noise ceiling (`--estimator linked\|free_replay\|same_position\|auto`) |
| `scripts/dev/fit_scorer_pilot.py` | RECONSTRUCTION of the 2026-08-15 pilot fit (provenance, not authority) |

Three things worth carrying forward:

* **Circularity break, and only where it is needed.** The OPPONENT-facing
  reference ("the opponent's best remaining vertex") is computed from
  `analytic_value.vertex_yield` under the PINNED `CHARLESWORTH_V0` table, so the
  design matrix is a constant function of the board rather than of the weights
  being fit. It is a per-CANDIDATE reference: settling a vertex removes it and
  its distance-1 neighbours from the opponent's option set, so
  `opponent_best_margin` reads the candidate against what the opponent would be
  LEFT with. Referencing the board-wide best instead made the column
  `base_value[v]` minus a constant — exactly a linear combination of the five
  pips columns plus an intercept, i.e. an unidentifiable column that could carry
  no denial signal at all (pinned numerically by
  `test_scorer_features.py::test_opponent_best_margin_is_not_a_linear_function_of_the_pips_columns`,
  which regresses the column on the pips block and requires a materially
  non-zero residual, with the rejected v1 column as the near-zero control).
  `expansion_value` is deliberately NOT pinned that way: D1 words it
  "own-yield-scored", so the target is worth pinned base yield plus
  `NEW_RESOURCE_BONUS` per resource the acting seat's prior picks do not
  produce. That is what makes "building to sheep" expressible, and it is why the
  feature differs between the two seats at the same decision point.
  `FEATURE_VERSION` is **v3**; a v1 or v2 artifact refuses to load rather than
  being scored against re-derived columns. **v3** (spec D1 as amended
  2026-08-21, owner-ratified) took the block from 18 columns to 16: it dropped
  `pips_total`, which was byte-exactly the sum of the five per-resource pips
  columns (`max|total - sum| == 0.0` over 13119 pooled candidate rows) and made
  the whole pips block infinitely collinear (VIF = inf, R^2 = 1.0; v3 reads
  7.4-11.5), and it merged `adjacency_block` into `opponent_best_margin`, which
  already rises on the same blocking event and says by how much. The merge
  leaves one identified denial weight rather than two halves; measured, it
  bought little numerically (the flag's own VIF was 1.15, its correlation with
  the margin +0.32, and the margin went 20.28 -> 19.44). The margin's residual
  collinearity is STRUCTURAL, against the pips block itself (R^2 = 0.937,
  VIF 15.98), so the denial weight is identified but not cleanly separated from
  raw production value.
* **The road model is FIT, not asserted — and the comparison is OUT OF SAMPLE.**
  "Point at the expansion target" ships as `ROAD_NULL_FEATURE`, a one-column null
  model the fitted head is REPORTED against, over 5 folds grouped by
  `game_seed` (the four picks of one board share a layout, so a row-wise split
  would leak). `beaten_by_fit` keys on the NLL both heads optimise; top-1 is
  reported alongside. In sample a 3-feature model nesting a 1-feature special
  case can hardly lose, so the in-sample read is kept in a separate
  `in_sample` block and never decides. A fit that loses to the null is a
  finding, and no test asserts otherwise — and the verdict DEPENDS ON THE
  CORPUS. On the pilot's **168-row split** the fit loses: NLL **0.9707** vs
  null **0.9704**, `beaten_by_fit` **False**, top-1 a dead heat at 0.5476. On
  the full **272-row fit corpus** it wins narrowly: **0.9435** vs **0.9511**,
  `beaten_by_fit` **True**, top-1 again a dead heat (0.5074). A margin that
  thin and that split-dependent is not a beaten null. (Both figures are
  re-derived under v3, which does not touch the road columns; an earlier
  revision of this bullet and of the test docstring filed the 168-split pair
  under the larger corpus's heading.)
* **Vehicle neutrality (D7).** The scorer needs a board, never a checkpoint. An
  import-graph test pins that `catan_rl.bc` / `catan_rl.gui` / the trainer /
  the league / search never enter its module graph, so it drops into either the
  synthetic-corpus fine-tune or setup-node search priors unchanged.

* **The exam grades DISTRIBUTIONS (D4 v2, owner-ratified 2026-08-21).** D0's
  replay put the owner's own top-1 self-agreement at 7/20 = 35% (Wilson
  [18, 57]) — a labeler ceiling the pilot scorer already sat at, so exact
  agreement can no longer discriminate. That figure is the **`free_replay`**
  estimator (session `553464b8` predates `replay_of`, so it is a free replay of
  `4905bb4b`); the narrower `same_position` estimator reads 6/8 = 75% on the
  same rows and is biased upward. **The corpus no longer holds zero linked
  pairs.** The 2026-08-24 clarity-tagged replay session (`1c49177d`) wrote 44
  `replay_of` rows, so the unbiased **`linked`** estimator now reads
  **32/44 = 72.7%** (Wilson [58, 84]) — the figure this same file already
  records truthfully under "V4-D0 outcome, recorded verbatim" below. Both
  numbers stand and neither supersedes the other, which is why the estimator
  name travels with every citation: the banked ceiling the bar structure was
  set against is the **`free_replay`** 7/20 = 35%, while the **`linked`**
  32/44 = 72.7% is a different (unbiased, forced-original) estimator on
  different rows and is NOT clear-restricted — only 1 of its 44 source rows
  was `clear`-tagged. `report_label_consistency.py` names its estimator and
  prints all three, so the spread can never be mistaken for a disagreement
  about arithmetic. The primary metric is the paired mean
  **log-probability** of the owner's pick (a proper scoring rule: a genuine
  k-way tie is best answered ~1/k each). Strictness is applied where the owner
  says so — top-1 on `clear`-tagged picks against a TWO-CLAUSE bar (estimator
  ratified 2026-08-21 after the conformance review): **point estimate ≥ 0.70
  AND Wilson lower bound ≥ 0.50**, and only once at least
  `MIN_CLEAR_PICKS = 10` picks carry the tag (below that the bar is
  `unmeasured`, never satisfied-by-default, and the gate still fails closed).
  Neither clause alone was acceptable: point-only passes 3 of 4 clear picks,
  while a lower bound at 0.70 fails even 9 of 10 and so is a bar on ~100%
  agreement rather than on 70%. Top-3 containment reported on `close` ones — and a
  calibration block reads the scorer's top-1 probability margin against those
  tags to map missing features.

The A.4 acceptance gate below is about the ANALYTIC table choice and is
unchanged. The fitted scorer has its own pre-registered gate. **PASS is exactly
four clauses**, all BOOLEAN (`report["pass_clauses"]`, and the set itself is
pinned by a test): ≥150 fresh blind-first picks, D3's ≥20% no-reveal control
satisfied, overall paired log-prob CI lower bound > 0, and the `clear` top-1
bar. That bar's three-valued reason (`satisfied` / `below_bar` / `unmeasured`)
is reported one level up as `report["clear_top1_bar_status"]`, deliberately
OUTSIDE the clause dict: `"unmeasured"` is truthy, and a reader summarising the
verdict as `all(pass_clauses.values())` must not read a failed-closed bar as a
satisfied one. The
**picks-2-4** comparison is the KILL bar's metric and appears nowhere in PASS —
promoting it would make the gate stricter than the one that was pre-registered.
The kill bar fires at 300 cumulative picks **counted on the same subset the
metric is evaluated on** (`no_reveal_only` whenever the two arms diverge), with
both n's reported explicitly. Then the D5 win-rate probe. The D5 probe forces **one seat's** opening at a time: forcing both seats
and summing over agent seats makes each arm 0.5 by symmetry and ΔWR identically
zero, which the spec's "ΔWR ≈ 0 is AMBIGUOUS" reading would have laundered as
evidence.

### A.1c — Candidate ladder + two-tier exam (spec `setup-scorer-v4-and-deciding-exam`, 2026-08)

**AS BUILT — Tier 1 machinery and screens only.** The D4 exam FAILED on the
clear bar alone (26/58 = 44.8% against point >= 0.70 AND Wilson LB >= 0.50; the
other three clauses passed). This slice builds the ladder that answers it and
the exam plumbing that will certify the answer. It does NOT run the deciding
exam, re-run the win-rate probe, or generate anything — all three are out of
scope by the spec's own non-goals.

| File | Role |
|---|---|
| `src/catan_rl/setup_phase/corpus.py` | the pre-exam / fresh-exam partition of the label store (V4-D2); the row-classification predicates the fit side and the gate side BOTH read |
| `src/catan_rl/setup_phase/identifiability.py` | V4-D2's four-check suite: exact collinearity (<1e-9), near-exact residual (>= 0.10), effective-example floor (>= 0.25), and VIF as a PUBLISHED measurement |
| `src/catan_rl/setup_phase/pooled_fit.py` | **L1** — shared weights + per-position deviations under a heavier penalty; lambda_dev and the root temperature both by grouped CV on `game_seed` |
| `src/catan_rl/setup_phase/fit.py` | `fit_temperature` / `out_of_fold_settlement_scores` / `out_of_fold_draft_search_scores` / `tempered` / `oof_protocol_for_seeds` — V4-D1's TEMPERATURE PARITY, shared by every rung |
| `src/catan_rl/setup_phase/scorer_features.py` | **L2** — `V4_EXTRA_FEATURE_NAMES` (7 columns) and the `v4` design, as a SECOND named design (`SETTLEMENT_DESIGNS`), not a `FEATURE_VERSION` bump |
| `src/catan_rl/setup_phase/draft_search.py` | **L3** — deterministic beam lookahead, POV-neutral pinned-yield leaf, `copy.deepcopy` cloning |
| `src/catan_rl/setup_phase/selection.py` | V4-D3 Tier 1: rank the screens, name ONE primary, write the family decision record |
| `scripts/run_v4_retrospective_screens.py` | fits every rung on the pre-exam rows and grades all of them retrospectively (`--reuse-existing` skips the ~47-minute L3 pass — both halves of it, the out-of-fold temperature fit AND the grading pass; the L0/L1/L2 head fits still run, since later rungs are built from them. Each written report carries a `provenance` stamp — corpus sha256, session-manifests sha256, baseline, `iters`, git sha, and `beam_width` for L3 alone — which a later reuse is validated against and REFUSED on a mismatch. The manifest hash is validated alongside the row hash because the exam population is resolved through `corpus.session_metadata`: a row's reveal arm and live scorer version are read out of `sessions/<id>/manifest.json`, so editing a manifest moves rows in and out of `fresh_exam_picks` without changing `scenarios.jsonl` at all, and a reuse validated on the corpus hash alone would rank a number measured over a DIFFERENT population; a report written before the stamp existed is reused as `reused_unstamped`) |
| `scripts/freeze_v4_primary.py` | refits the selected primary on the pre-exam corpus and writes the version-stamped artifact whose sha Tier 2 is read against — for ANY rung: 1-2 freeze a pooled head at `v2`, 0 and 3 freeze a static one (3's is its beam prior, stamped `v2d` with the search configuration in provenance, its root temperature NOT folded into the weights, and static grading of it REFUSED at the gate boundary) |

**Three grading modes** (`gate.evaluate_gate(exam_mode=...)`):

| Mode | Grader | `gate_eligible` | `kill_bar.basis` |
|---|---|---|---|
| `stamp` (DEFAULT) | the scorer version live at label time (D6) | true | `label_time_stamped_picks` |
| `blind_forward` | ONE candidate artifact, fitted WITHOUT these picks | true | `blind_forward_picks` |
| `retrospective` | the same, and `passes` is FORCED false | **false** | `blind_forward_picks` |

`stamp` is the default everywhere, so no pre-V4 caller changes meaning. The D6
amendment `blind_forward` records: `relational_weights` is keyed by the
CANDIDATE artifact's version rather than by the label-time stamp, because in
those modes there is exactly one grader and a label-time key would name a
scorer that graded nothing. The whitelist is extended to the seven L2 columns.

`retrospective` is Tier 1 — **KILL-ONLY and SELECTION**. Leakage biases toward
passing, so a kill is trustworthy and a RANKING under common leakage survives
it; the LEVEL does not. Every report prints the measured optimism of the fit
channel alone (+0.0633 nats / +3.5 pp clear top-1, zero new features) and
`passes` is false structurally, not incidentally — the test that pins this
feeds in an input that PASSES in `stamp` mode.

**Temperature parity (V4-D1).** "EVERY candidate on the ladder gets the same
fitted-temperature treatment (parity)" is load-bearing, not tidiness: the
selection metric is a paired mean log-probability under a softmax over each
candidate's RAW scores, which is not invariant to scale, and L3's scores are
Charlesworth pinned-yield differences while L1/L2's are standardised logits.
An earlier cut fitted a temperature for L1 and L2 only and left L0 and L3 at
the unfitted 1.0 — a ladder where only some rungs are calibrated compares
tuning against architecture, which is the one thing this ladder exists not to
do, and the roadmap then used the L3 ranking to dismiss L3. All four rungs now
carry a fitted temperature and every screen records it with its PROTOCOL.

The protocols are not literally identical, and the table says which is which:
L1/L2 select `T` JOINTLY with `lambda_dev` on the pooled grouped CV, while L0
and L3 — neither of which has a `lambda_dev` — fit `T` on OUT-OF-FOLD scores
and apply it at grade time to a full-corpus head. Same `game_seed` grouping,
same `TEMPERATURE_GRID`, same `k = 5` throughout.

| Rung | Protocol | Why that one |
|---|---|---|
| L0 | grouped-CV OUT-OF-FOLD on `game_seed` | the head is fitted, so its own training scores would pick a temperature that flatters it |
| L1, L2 | grouped CV on `game_seed`, jointly with `lambda_dev` | one grid over `(lambda_dev, T)`, held-out NLL the criterion |
| L3 | grouped-CV OUT-OF-FOLD on `game_seed` | same protocol as L0, for the same reason: the beam PRIOR is a fitted head, so roots produced under a prior that saw the row pick a temperature that flatters it. L1/L2's variant (joint with `lambda_dev`) does not apply — L3 has no `lambda_dev` |

No rung's temperature ever sees a fresh exam pick.

The recorded protocol token is **derived, never asserted**: L0 and L3 both
stamp `fit.oof_protocol_for_seeds(...)`, which runs the same
`folds_by_game_seed` arithmetic the out-of-fold helpers use and returns
`in_sample_fallback_fewer_than_two_game_seeds` on a corpus too small to hold
a board out — the case where those helpers silently degrade to an in-sample
head. A hardcoded out-of-fold literal would then assert exactly the false
protocol claim Amendment A1.1 voided the first L3 kill verdict over. On the
272-row pre-exam corpus both rungs stamp
`grouped_cv_out_of_fold_on_game_seed`.

**`divergence_status`** replaces the bare boolean's role in the anchoring
control: `untestable_single_arm` whenever the arms could not be COMPARED — one
arm present, or an arm too small to form a paired block (fewer than 2 picks) —
so no uncomparable set can read as a vacuous `arms_divergent: false`. The status
is derived from the same paired blocks the CI-overlap test consumes, not from
arm presence, which keeps the two in lockstep.
The `arms_divergent` KEY is kept alongside it for continuity with the pre-V4
reports; on an uncomparable set its value is `null`, never `false`.

**Per-position clarity breakdown** ships as `report["clarity_by_position"]` —
a separate key from `report["clarity"]`, on purpose: the bar is still read on
the POOLED subset exactly as pre-registered, and four per-position bars would
be four chances to fail a gate registered with one.

**The pos-3/4 degeneracy is resolved by measurement, not assertion.**
`n_hexes_x_second` is identically zero at positions 1-2 and byte-identical to
`n_adjacent_hexes` at positions 3-4 (`max|diff| == 0.0`), because
`is_second_settlement` is `len(own) >= 1` and the snake order is `(0,1,1,0)`.
It carries zero independent information at EVERY position under any
per-position parameterisation, so L1 DROPS it and records the drop in the fit
metrics. `tests/unit/setup_phase/test_identifiability.py` pins both facts.

**Tier 1 screens — MEASURED (2026-08-24; L3 re-measured 2026-08-25 under
Amendment A1.1's out-of-fold temperature, family decision unchanged).** Fit corpus: 272 effective pre-exam
rows (615 store rows -> pre-exam, deduplicated `first-labeled`); graded on the
279 fresh D4 exam picks in `retrospective` mode against `ptr_v1_u500`, whose
grades were computed ONCE and injected into all four screens.

| Candidate | rung | fitted `T` | paired log-prob delta vs u500 | vs CONTROL | `clear` top-1 | grouped-CV NLL |
|---|---|---|---|---|---|---|
| `L0_v3_pooled` (control) | 0 | 1.0 | +14.134 | — | 26/58 = **44.8%** | 1.972 |
| `L1_per_position_v3` | 1 | 1.0 | +14.222 | +0.088 | 29/58 = 50.0% | 1.871 |
| **`L2_v4_features`** | 2 | 1.2 | **+14.349** | **+0.215** | **38/58 = 65.5%** | **1.666** |
| `L3_draft_search` | 3 | 1.2 (out-of-fold) | +13.594 | **-0.540** | 15/58 = 25.9% | n/a (not a fitted head) |

Read these as a RANKING and nothing else — every report is
`gate_eligible: false`, `passes: false`, and the fit channel's measured optimism
(+0.0633 nats / +3.5 pp clear) is printed in each report body.

Three things the screens actually establish:

* **The control reproduces the banked exam number exactly.** `L0` refit on the
  pre-exam corpus scores 26/58 = 44.8% on the clear bar, which is the D4 result
  to the pick. The screening pipeline is therefore reading the same quantity the
  failed exam read, and the ladder's movement is not a change of measurement.
* **The ladder moves, cheapest-first, on the selection headline.** Grouped-CV
  NLL falls monotonically 1.972 -> 1.871 -> 1.666, and the clear-pick rate rises
  44.8% -> 50.0% -> 65.5%. `L2` is the primary.
* **`L3` is the worst rung on this data**, and by a wide margin on the clear
  subset (15/58 = 25.9%). The comparison is a fair one *as of the A1.1 refit*:
  L3 carries a GROUPED-CV OUT-OF-FOLD temperature — every one of the 272
  pre-exam roots searched under a beam prior refit without its own `game_seed`
  fold — which selects **T = 1.2**, interior to the grid, at a held-out NLL of
  **2.4153** against **2.4687** at the unfitted 1.0, i.e. the calibration is
  worth **0.0534 nats** out of fold. The deficit is therefore architecture and
  not calibration.

  Be plain about the history, because Amendment A1.1 requires it: the FIRST cut
  fitted this temperature **in sample** — the beam prior was L0's head fit on
  all 272 rows and the NLL was minimised on roots produced from those same rows
  — and an earlier version of this roadmap asserted a "CV-fitted temperature
  ... worth +0.069 nats" that did not exist. A1.1 VOIDED the L3 kill verdict
  until the refit, and the verdict below is restated from the refit's numbers
  alone. What the refit changed: nothing material. `T` still lands on 1.2, the
  paired delta is **+13.5943** (was +13.594), the clear rate is 15/58, and the
  deficit against the control is **-0.540 nats**. The kill stands, now on an
  honest protocol. It is not
  killed by V4-D4's rule — the kill metric is u500-relative and its paired delta
  is still strongly positive — but it **LOSES TO THE CONTROL** by 0.540 nats,
  which the family decision now records as `beats_control: false` and
  `rungs_worse_than_control: ["L3_draft_search"]`. A rung that cannot beat the
  shipped design on data that favours it has nothing to certify, and it does
  not earn its ~50-minute pass (measured; see **L3 measured cost** below). Worth naming honestly: the beam prior is `L0`'s
  static head and the leaf is the pinned Charlesworth yield, so `L3` is largely
  re-deriving a pip-count ordering with lookahead attached, and the owner's
  clear picks are exactly where that ordering was already known to disagree
  with them.

**The kill rule reads V4-D4's metric, not the selection metric.** V4-D4 names
"picks-2-4 paired log-prob" and says the metric is UNCHANGED, so
`selection.killed()` reads `report["kill_bar"]["delta_gt_0"]` — the gate's own
picks-2-4 computation — rather than the OVERALL delta that is the SELECTION
metric. The two are different subsets (pick 1 is the position where u500
already matches the owner ~55%), and on this data they agree on sign and order
(overall 14.134 / 14.222 / 14.349 / 13.594 against picks-2-4 16.941 / 17.047 /
17.197 / 16.378), so the recorded decision is unchanged — but a family decision
that applied a quantity the spec does not name would be the substitution
pre-registration exists to prevent. `family_decision` now records both under
`selection_metric` and `kill_metric`, and `rank_candidates` REFUSES a family
whose members were graded over different pick subsets (`evaluate_gate` narrows
`gate_subset` to `no_reveal_only` whenever one candidate's D3 arms diverge, and
a ~139-pick delta ranked against three 279-pick deltas would say nothing about
architecture). All four screens here: `all_fresh_picks`, n=279.

**What the kill rule can and cannot do.** V4-D4 pins the kill metric to the
u500 baseline, and u500's corner head is a near-degenerate density — which is
why the D4 paired log-prob clause passed at ~9 SE for a scorer that FAILED the
exam. Every rung here scores +13.5 to +14.3 nats against it and `all_killed` is
false, so on this corpus the kill rule kills nothing. That is a property of the
baseline, not a finding about the ladder, and this slice does not re-legislate
it (the bar is ratified). What it adds instead is the CONTROL reading above —
additive, recorded per candidate, and the number a reader should look at first.

**Identifiability findings (`runs/analysis/v4_identifiability.json`).** The
suite is BINDING for exactly one column — `grant_hardness`, which V4-D1 ships
"only if it survives V4-D2's identifiability suite". Every other column in the
design is ratified BY NAME, so its readings are PUBLISHED with caveats and
never acted on. That is the same treatment V4-D2 gives VIF, and for the same
reason: a check that can veto a ratified design is a check re-litigating the
spec.

**This includes check (a), exact collinearity.** An earlier cut of the screens
let (a) drop anything, which dropped `engine_pips_after` — a column V4-D1 names
explicitly, "a RAW BILINEAR term (`new_coverage_pips_builders x
engine_pips_after`) with BOTH main effects present" — and froze a primary
carrying the interaction with one of its ratified main effects absent. Besides
being a departure from a ratified decision, the rule was arbitrarily
asymmetric: the same suite reads **`pips_wheat`, `pips_ore`, `pips_sheep`,
`n_distinct_resources`, `n_new_resources`, `n_adjacent_hexes`,
`n_hexes_x_second` and `opponent_new_resources`** as exactly collinear at one
position or another, and every one of those is kept because it is ratified v3.
A rule that keeps eight ratified exact-collinear columns and drops the ninth is
not a rule. The design now carries `engine_pips_after` as V4-D1 ratified it,
and the finding is published:

* **`engine_pips_after` — EXACT collinearity, residual ~1e-14 at every
  position, PUBLISHED (kept).** Within one decision point the seat's prior is
  constant, so an uncapped "engine pips after this pick" is identically
  `pips_wheat + pips_ore + pips_sheep` plus an example constant. The caveat
  this carries is about what the WEIGHTS mean, not about whether the column
  ships: inside an exactly-collinear group the fit sees one direction, and the
  per-column split of its weight is set by the L2 penalty rather than by the
  board. Read `{pips_wheat, pips_ore, pips_sheep, engine_pips_after}` as a
  GROUP, never as "ore is worth w". A conditional logit cannot carry an
  alternative-invariant main effect in any other form — this is structural, not
  a matter of degree — and the BILINEAR term the main effect exists to support
  is separately identified (residual 0.23-0.54) and unaffected. It is **not a
  no-op on the fit**, either, and the caveat now says so: four L2-penalised
  standardised columns spanning ONE direction reach a given effect at a smaller
  total penalty than one column would, so carrying `engine_pips_after`
  materially WEAKENS the shrinkage on the wheat/ore/sheep direction. That is a
  consequence for what was FITTED, not only for how a published weight reads,
  and it is a cost the ratified design pays knowingly. The caveat travels with
  the numbers rather than beside them: the exam report's
  `relational_weights_note` — the field a reader of `relational_weights` sees —
  now carries it, not only the screen's `fit` block.
* **`grant_hardness` — effective-example floor. DROPPED, and the only column
  the suite may drop.** Alive only where the acting seat already has picks
  (positions 3-4, its claimed range); there it reads residual 0.83 / 0.90 but
  non-zero within-example variance in only 30.9% of position-3 examples and
  **13.2% of position-4 examples**, under the 25% floor. This is the designed
  outcome of V4-D1's "only if it survives", not a defect.

`adjacent_to_own_prior` is claimed at positions 3-4 only, for the same reason
`grant_hardness` is — the snake order gives the acting seat no prior settlement
before position 3 — and it clears both bounds there (residual 0.94 / 0.94,
effective examples 1.00 / 1.00).

**Pre-existing v3 exact collinearities, published for the first time here.**
They are NOT artifacts of the v4 columns: re-running `identifiability_report`
on the v3-only design over the same 272 pre-exam rows still reads
`n_distinct_resources` identical to `n_new_resources` at positions 1 AND 2, with
`opponent_new_resources` joining them at position 1 (residuals ~1e-15). At
position 1 nothing on the board is "already owned", so "distinct resources
here" and "NEW resources here" are the same count by construction. Under L1/L2's
per-position parameterisation those positions get their OWN weight vectors, so
the published `settlement.by_position` weights for those columns at positions
1-2 are a ridge split of one direction and are not separately identified. The
same caveat applies as above, and it bounds the slice's own headline: the
published "ore is worth w" number is a number about the board only where the
column is identified, which the report now says per column and per position.

**The clip-threshold sensitivity report was NOT produced.** V4-D1 permits the
clip gate "only as a pre-registered sensitivity report" at thresholds
{6, 8, 10}. It is permitted, not required, and this slice did not build the
machinery or run it — the raw bilinear term ships as the ratified form and no
clipped variant exists anywhere in `src/catan_rl/setup_phase` or `scripts/`.
Recorded as skipped rather than left to read as delivered.

**The winning primary's `lambda_dev` was selected at the FLOOR of its grid.**
`LAMBDA_DEVIATION_GRID = (0.003, 0.01, 0.03, 0.1, 0.3)` starts at 3x the shared
`lambda` of 1e-3, and the grouped CV picked `0.003` for L2 (L1 picked `0.03`,
interior). A boundary selection means the CV wanted to go further in that
direction and the grid stopped it — and the direction here is "penalise the
per-position deviations LESS", i.e. toward the fully-free per-position fit
V4-D1 rejected as underpowered. L2 fits 100 parameters on 272 examples (2.7
examples per parameter, against the 4.6 V4-D1 already called underpowered), so
the deviation penalty is the thing that is supposed to buy that power back and
at 3e-3 it is barely engaged. Recorded, not silently accepted:
`fit.selection.l2_deviation_boundary` is now written into every pooled screen
alongside `temperature_boundary` and both grids. Whether to extend the grid
downward is an owner call, not an implementer one — it changes what "partially
pooled" means for the frozen primary.

What ships instead is a MEASUREMENT of what lies past the boundary, with the
default grid untouched. `EXTENDED_LAMBDA_DEVIATION_GRID` adds `0.001` and `0.002`
below the default (it cannot go lower: `_fit_partially_pooled` REFUSES
`lambda_dev < lambda = 1e-3`) and is reachable only through
`scripts/run_v4_retrospective_screens.py --lambda-dev-sensitivity`, which
refits L2 on it and writes `runs/analysis/v4_lambda_dev_sensitivity.json`
(`applied_to_primary: false`). Extending the DEFAULT grid was rejected
deliberately: it would make the committed L2 screen and the frozen
`scorer_weights_v2.json` unreproducible at HEAD, and adopting its answer means
refitting and refreezing the primary — which Amendment A1 reserves for the
owner.

**MEASURED (2026-08-25): the boundary is not binding.** The extension can only
run to `0.001`, because `_fit_partially_pooled` REFUSES `lambda_dev < lambda`
outright — below the shared `lambda` of 1e-3 the parameterisation stops being
partial pooling — so the default minimum of `0.003` sits just two rungs above a
structural wall, and `EXTENDED_LAMBDA_DEVIATION_GRID` is
`(0.001, 0.002, 0.003, 0.01, 0.03, 0.1, 0.3)`. Refitting L2 over it selects
**the same `lambda_dev = 0.003`** at the same `T = 1.2` and the same grouped-CV
NLL **1.6663**: `delta_cv_nll = +0.0000`. The boundary selection was an artifact
of where the grid happened to start, not a fit straining against a limit, and
there is nothing here that would justify a refreeze.

**Screen schema: `relational_weights_status` is carried by L3 only.** The
committed `v4_retro_L0_*` / `L1_*` / `L2_*` JSONs were written 2026-08-24,
before that field existed, and were REUSED (`--reuse-existing`) when the
Amendment A1.1 refit regenerated L3 alone — so three of the four rungs lack the
key. Re-running them at HEAD reproduces every NUMBER bit-identically and adds
exactly that one block (verified by diff against a scratch out-dir), so
"reproducible at HEAD" above is a claim about the numbers a screen reports, not
about byte equality with a file written before a reporting field was added.
Regenerating the three is an owner call rather than an implementer one: it
costs the pooled L2 pass and rewrites the very record the frozen primary was
selected from, for zero change in any measurement.

The same holds for the `provenance` stamp added afterwards: all four committed
`v4_retro_*.json` predate it, so `v4_family_decision.json` records every one of
them as `source: "reused_unstamped"` with a null `report_generated_at`. That is
the honest reading — there is no record of the inputs those four were measured
under, which is exactly the gap the stamp closes going forward — and it is why
a reuse of an unstamped report is never refused.

**V4-D3's `feature_version` clause — the deviation, and Amendment A1.2 that
ratifies it.** V4-D3 AS WRITTEN said `feature_version` bumps "only if L2/L3
wins selection". **L2 won, and this implementation did not bump it.** That was
a real deviation from a ratified decision, made by the implementer and not
authorised at the time. **Amendment A1.2 (2026-08-25) ratifies the
`settlement_design` dispatch going forward** and supersedes that sentence:
`FEATURE_VERSION` stays the BASE-DESIGN tag, each artifact names its own
settlement design, and AC4 is STRENGTHENED — v1 and v2 both stay loadable at
HEAD indefinitely, not merely until the next bump. Everything below is why the
dispatch is a good design, never a claim that it was already permitted.

Bumping would make `load_weights` raise
`ScorerVersionError` on `scorer_weights_v1.json` and break AC4's "both artifacts
loadable at HEAD", and it would make the committed v3-graded exam JSON
(`runs/analysis/d4_exam_v1.json`, 44.8%) unreproducible at HEAD — which is the
ordering AC4 pins in the other direction. The v4 columns therefore ship as a
SECOND NAMED DESIGN (`SETTLEMENT_DESIGNS`), and the guarantee the bump would
have given is replaced by a `settlement_design` stamp checked on the LOAD side
of **both** artifact kinds: `pooled_from_dict` and `SetupScorer.from_dict` each
refuse a payload naming an unknown design or carrying a column that design does
not contain. (An earlier cut had the check on the pooled path only, which left
`fit_scorer(..., design="v4")` — public and tested — writing a 23-column static
artifact stamped `feature_version: v3` and nothing to catch it.)

Be plain about what the substitute does NOT cover: a design stamp catches an
unknown design name and unknown columns, but **not a change in the arithmetic
of a column inside a known design** — which is precisely what a
`FEATURE_VERSION` bump exists to catch. Changing what an existing v3 or v4
column computes still requires a `FEATURE_VERSION` bump, and this slice's
non-bump is not a licence to skip one. That gap is the honest cost of A1.2's
dispatch, and A1.2 accepts it with the cost named.

**A `v2d` artifact refuses static grading.** The draft-search rung freezes its
BEAM PRIOR — the head that orders which children get expanded — while the
quantity the exam grades is the backed-up `CHARLESWORTH_V0` leaf that
`draft_search.root_scores` produces. Grading a pick by scoring that head
directly measures a DIFFERENT MODEL and reports the answer as the candidate's.
`SetupScorer.refuse_static_grading` now raises `DraftSearchArtifactError` on
any artifact stamped `v2d` or carrying a `draft_search` provenance block —
either signal alone, since both are written by the same freeze step — and is
called from `score_vertices_for`, `fit.settlement_grades` and
`gate.evaluate_gate`. The rung still enters the gate through
`candidate_grades`, as it always did. The first cut relied on a provenance
`note` saying the same thing; a note does not raise, and the path is dormant
only while L2 is primary. The same freeze step also stopped folding the ROOT
softmax temperature into the beam prior's LOGIT weights (different quantity,
different units — a scale mismatch on top of the wrong model); it is published
as `draft_search.root_temperature` with
`temperature_folded_into_weights: false`.

**Frozen primary.** `data/setup_phase/scorer_weights_v2.json`, artifact version
`v2`, kind `pooled_per_position`, **21 fitted columns** (v3's 16 minus
`n_hexes_x_second`, plus the six surviving V4 columns — `engine_pips_after`
among them, so the bilinear term ships WITH both ratified main effects), fit on
the pre-exam corpus at `T = 1.2`.
**sha256 `9e07739b232155bbccd93fc0fa11ea645060cd26042ccde7b7e4ef8a23349584`.**
Its provenance records `tier_2_status: "NOT RUN — this artifact has not been
certified"`, because a version stamp on its own reads like an endorsement.
`data/setup_phase/scorer_weights_v1.json` (the static v3 artifact the D4 exam
was graded with) is committed beside it, so both artifacts load at HEAD with
distinct versions and distinct loaders —
`tests/unit/setup_phase/test_frozen_artifacts.py` pins that, including that the
two loaders REFUSE each other's payloads.

**L3 measured cost.** One position-1 root at K=8 to the end of the draft is
~18 s on an M1 Pro (3942 expanded nodes at ~4.4 ms each: a `SetupContext`
build, a generator deepcopy and a feature block per node); positions 2/3/4 are
~2 s / ~0.25 s / ~0 s. The spec's ~12-minute full-corpus estimate is therefore
optimistic. Temperature parity makes L3 **two** passes, not one — a 272-row
pre-exam pass to fit the temperature and a 279-pick pass to grade — and the
measured wall clock for both together was **47 minutes**. Recorded rather than
rounded. Amendment A1.1's out-of-fold refit does **not** multiply that by `k`:
every pre-exam row is searched exactly once, held out of exactly one of the 5
folds, so the added cost is 5 cheap head refits (~40 s each) on top of the same
272 searches. The re-measured pass on 2026-08-25 took **~50 minutes**. The full pass is behind
`make draft-search-full`; `make test-unit` carries
`-m "not draft_search_full"`, which is what actually excludes it — registering
the marker alone would not.

**V4-D0 outcome, recorded verbatim.** The clarity-tagged replay session ran
2026-08-24 (session `1c49177d`, 44 replay rows / 11 boards): overall settlement
self-agreement 72.7% (32/44); pos1 (fully blind) 64% (7/11), pooled with the
earlier blind pos1 = 11/16 ~ 69%; pos2-4 carry the documented forced-original
anchor bias. **ZERO clear-tagged replay rows**, so the clear-restricted ceiling
remains UNMEASURED — the spec's recorded assumption stands (no contrary
evidence; the V4-D0 contingency does not fire) and the 0.70 bar still rests on
the unmeasured assumption that clear-tagged picks carry ~zero labeler noise.

**The frozen primary is runnable end to end**, which a freeze that no session
can stamp and no CLI can grade would not be. Both tools that Tier 2 needs open
EITHER artifact kind through `pooled_fit.load_artifact`:

- **Label** the deciding session with
  `catan-rl-label-setup --no-reveal --scorer-weights data/setup_phase/scorer_weights_v2.json`.
  `--no-reveal` still REQUIRES `--scorer-weights` (the manifest's version stamp
  is what makes a control pick countable), and the pooled artifact now supplies
  that stamp. It is refused in REVEAL mode, deliberately: a pooled artifact
  carries a settlement head only, and half an overlay is worse than none.
- **Grade** it with
  `scripts/eval_scorer_vs_u500.py --exam-mode blind_forward --scorer v2=data/setup_phase/scorer_weights_v2.json`.
  `blind_forward` hands ONE candidate every pick and keys `relational_weights`
  by that artifact's version; the CLI refuses more than one `--scorer` in that
  mode, because two candidates would be two shots at the same alpha. Verified
  against the Tier 1 screen: the frozen artifact reproduces `L2_v4_features`'s
  grading of the existing 279 picks to the digit (mean log-prob -1.70694,
  top-1 0.4444).

**Still owed (out of this slice, per the spec):** Tier 2, the prospective
deciding exam (>= 200 picks, `--no-reveal`, labeled AFTER the primary's
artifact is frozen); the forced-opening ΔWR probe re-run with the winning
artifact; and the owner's D7 vehicle decision. Synthetic generation unlocks on
all three (V4-D5), never on a Tier 1 number.

### Miss review + the clarity ceiling (spec `miss-review-and-clarity-ceiling`, 2026-08-27)

Two SEPARATE sittings off the frozen primary, and they must not fuse: the
reveal Part A is built around is exactly what Part B's measurement forbids, and
that refusal is ratified in four places.

**Part A — the clear-miss review (`scripts/review_misses.py`).** A READ-ONLY
viewer over the boards where the owner tagged his pick `clear` and the primary
disagreed. The set is DERIVED at run time by re-grading the `clear` fresh exam
picks through `pooled_fit.LoadedArtifact.pick_grades` — the same arithmetic the
committed `L2_v4_features` screen ranked the primary by, and it reproduces that
screen's 38 hits / 20 misses exactly. It is never a hardcoded list: Part B grows
the `clear` subset, and a frozen list would make the tool describe only
2026-08-27. It writes ONE file,
`runs/analysis/miss_review_<review_session_id>.json`, and no label row;
`annotations.jsonl` stays hand-authored, because the v4 feature set came from
eight boards described in prose, not from three keystrokes.

**No re-scored clear rate is emitted, under any key name.** If the owner
re-tags `clear` → `close` at rate *r* independently of whether the formula hit,
the corrected rate is `38(1−r) / [(38+20)(1−r)] = 38/58` for EVERY *r* — the
headline is null in expectation, and what survives is a noise channel on a
clause `gate.py` marks "revisable only upward". So the artifact carries counts
and no ratio, its key set is disjoint from the gate's clause names (enforced at
write time and pinned by a test), and it re-emits the screen's
`gate_eligible: false` plus the retrospective exam note verbatim. The
admissible statistic, if a quantitative read is ever wanted from a clarity
re-adjudication, is the DIFFERENTIAL re-tag rate (misses vs hits) with a
two-proportion CI — recorded here so the rejected one is not re-derived.

**Part B — the clear ceiling, with the RATIFIED instrument. No new code.** A
later sitting on FRESH boards:
`catan-rl-label-setup --replay-boards N --no-reveal --scorer-weights data/setup_phase/scorer_weights_v2.json`,
`S`/`B` live, sourced from a session holding clear-tagged rows. It measures the
tag prospectively instead of re-litigating a past one, and its rows are ones the
`linked` estimator can honestly consume.

**This round can make Tier 2 HARDER, and no bar is amended either way.** The
two-clause clear bar (point ≥ `CLEAR_TOP1_BAR` 0.70 AND Wilson lower bound ≥
`CLEAR_TOP1_CI_FLOOR` 0.50) tightens as its subset shrinks. At n=200 fresh
picks: today's 20.8% clear-tag rate (58 of 279) gives 42 clear picks and needs
30/42 = **0.714**; 15% gives 30 and needs 21/30 = **0.700**; 10% gives 20 and
needs 15/20 = **0.750**; 5% gives exactly the `MIN_CLEAR_PICKS` floor of 10 and
needs 9/10 = **0.900**. So a 200-pick Tier 2 UNDER-POWERS clause 4 at any
post-review clear rate below ~15% — stated plainly here, as D6 requires, rather
than re-sizing the sitting. The arithmetic is computed in
`tests/unit/setup_phase/test_gate.py::TestClearBarGetsHARDERAsTheClearSubsetShrinks`,
not merely asserted here.

**`replay_of` is not overloaded (D5).** Part A writes no label rows at all, so
nothing reaches `consistency.pair_replay_rows`. Any FUTURE review variant that
does write them uses a DISTINCT field (`review_of` / `replay_kind`) and
`pair_replay_rows` keeps filtering on `replay_of` alone — pinned by a test.
Absorbing reveal-exposed rows into the `linked` pool would falsify that
estimator's own `ESTIMATOR_BIAS` string ("unbiased: forced-original") and take
it from 44 D0-protocol pairs to 76% contaminated.

**Owner decision owed BEFORE Tier 2 is paid for:** the `lambda_dev` floor
selection recorded above. Tier 2 is a >= 200-pick prospective session spent on
this exact artifact, so a boundary-selected hyperparameter on the frozen
primary is worth resolving first — extend the grid downward and re-freeze, or
accept 3e-3 on the record. Either way it is a ratification-level call, not an
implementer one.

### A.2 — Resource-weight calibration (dual-table approach, per §0.2 decision)

**Calibration source decision** (recorded 2026-06-03): no champion ckpt available; ship two named tables and let §A.4 pick.

**Table 1 — Charlesworth's published prior** (`charlesworth_v0`): hardcoded `{WOOD: 1.0, BRICK: 1.0, WHEAT: 1.0, ORE: 1.1, SHEEP: 0.7}`. Ships as a static constant in `src/catan_rl/setup_phase/resource_weights.py` (new file). No calibration step required.

**Table 2 — Heuristic-derived** (`heuristic_v0`): fit NNLS against v2 heuristic-vs-heuristic end-game resource shares. File (new): `scripts/calibrate_setup_resource_weights.py`. Runs `n_games=2000` heuristic-vs-heuristic games (no model needed; only the v2 heuristic in `src/catan_rl/agents/heuristic.py`), records per-game **end-game resource accounting** per player (engine broadcast event bus exposes this), fits weights by minimizing `||analytic_score(start_vertices) − terminal_resource_share||²` via NNLS over the 5-resource simplex. Output: `data/setup_phase/resource_weights_heuristic_v0.json` with `{wood:..., brick:..., wheat:..., ore:..., sheep:...}` + provenance block (`source: heuristic_vs_heuristic`, `n_games`, `seed`, `fit_residual`, `fit_date`).

**Why heuristic-derived is informative even without a champion**: the heuristic plays to its own dot-count value function; the weights it converges to are NOT a principled "win-correlated" signal, but they ARE a reproducible alternative-to-prior that can be ablated against Charlesworth. If the heuristic-derived weights diverge wildly from Charlesworth's, that's diagnostic.

**Table 3 — Champion-derived** (`champion_v0`): **DEFERRED**. Same calibration code path as Table 2 but sourced from a v2 PPO champion's end-game accounting once one exists. Tracked as a follow-up; not gating Phase A.

**Tests** (`tests/unit/setup_phase/test_weight_calibration.py`):
- `test_charlesworth_table_loadable` — Table 1 constant is importable, has all 5 keys, all values in `(0, 2.0)`.
- `test_heuristic_calibration_reproducible_given_seed` — running the calibrator twice with the same seed produces bit-identical Table 2 weights.
- `test_heuristic_weights_sum_close_to_target` — Table 2 weights sum to within ±20% of 5.0 (relaxed vs the original ±5% — heuristic is biased and this is acceptable noise).
- `test_weight_tables_named_registry` — both tables are accessible via a `get_resource_weight_table(name: str)` entry point that returns a dict.

**Tests** (`tests/unit/setup_phase/test_weight_calibration.py`):
- `test_calibration_reproducible_given_seed` — running the calibrator twice with the same seed + checkpoint produces bit-identical weights.
- `test_weights_sum_close_to_target` — the fitted weights sum to within ±5% of the 5-component baseline (5.0), guarding against degenerate all-zero or all-large fits.
- `test_weights_charlesworth_alternative_available` — both named tables loadable from one entry point.

### A.3 — Trainer integration

**File (modified)**: `src/catan_rl/setup_phase/setup_trainer.py` (creates this v2 path; the v1 trainer was `src/catan_rl/rl/setup/`).

The setup trainer's MC scoring call site (the inner loop that produces `mc_value` per `(board_seed, decision_index)`) is replaced by `all_vertex_yields(board, resource_weight)`. The trainer's public API — what the main policy head consumes via `pretrain_setup_heads.py` / its v2 equivalent — is **preserved**: it still emits `(obs, action_corner, action_edge, decision_index, value)` rows. `value` is now the analytic score, not an MC win-rate proxy; the loss code path is identical.

**Lineage fork**: the setup-head checkpoint is renamed `checkpoints/setup_pretrain_analytic/<run_id>/pretrain_final.pt` so the MC and analytic lineages coexist on disk; the merge script (`scripts/merge_setup_heads.py` per v1 §5) takes `--scorer {mc|analytic}` and refuses to merge if the source scorer doesn't match the expected lineage tag.

**Tests** (`tests/integration/setup_phase/test_analytic_trainer.py`):
- `test_low_noise_reference_equivalence` — synthesize a low-noise reference board (forced chip layout, no dice randomness, n_rollouts=∞ MC limit), verify MC and analytic agree to within float ε. The senior asked for this explicitly.
- `test_step_wall_time_10x_faster_than_mc` — time both paths on 100 positions; assert analytic ≥ 10× faster.

### A.4 — Acceptance gate

**Gate A** (compound; all pass):
1. **Analytic vs MC ablation** at matched setup-pretrain budget: 200 games × 5 seeds × 2 seats vs heuristic opponent (no champion-vs-champion available — gating opponent is the v2 heuristic). Symmetrized WR(analytic) − WR(MC) ≥ +0.005 with Wilson 95% CI clearing zero. Run the ablation TWICE — once per resource-weight table (Charlesworth `charlesworth_v0`, heuristic-derived `heuristic_v0`) — pick the winner.
2. **Wall-time** per setup-training step ≥ 10× faster than the MC equivalent at matched `n_positions`.
3. **§A.3 low-noise equivalence test** green (analytic ≈ MC at n_rollouts=∞ on a deterministic reference board).
4. **Sanity canary**: heuristic-WR over 200 games not regressed by > 2pp relative to the pre-analytic-scorer setup-pretrain run (catches catastrophic encoder contamination via head retraining).

**STOP/RESUME after Gate A**: record (a) which resource-weight table won the ablation, (b) the realized WR delta, (c) the wall-time multiplier in `MEMORY.md`. **Decision points**:
- If Gate A.1 fails for BOTH tables but A.2-A.4 pass → analytic scorer is *available* (correct, fast) but does not lift WR. Setup heads are saturated; merge as a correctness fix; Phase B becomes the next intervention.
- If Gate A.1 passes for one table but not the other → the winner becomes default; record the loser as deprecated.
- If Gate A.1 passes for both tables → pick the simpler one (Charlesworth) as default; document the heuristic-derived as an alternative for future re-ablation against a real champion.

---

## Phase B — Port-aware D6 symmetry augmentation

**Problem.** `symmetry_tables.py` exports `tile_perm`, `corner_perm`, `edge_perm`, `within_tile_corner_perm`, `within_tile_edge_perm` — **but no `port_perm`**. The senior's catch: ports are assigned to specific vertex positions on the board's outer ring; under D6 rotation the *vertex* the port lives at moves, but `obs_encoder.py`'s `_vertex_port_static` table (a static (54, 7) one-hot built once per encoder construction) was assembled from the engine's port→vertex assignment at encoder-init time and is permuted via the corner axis (`vertex_features` ride the corner perm in `dihedral.py:15-17`).

The augmentation is correct *for the per-vertex port one-hot it sees*, but the BC pipeline canonicalizes labels through D6 expecting the engine's port layout to also rotate; at eval time the engine presents ports at the engine-fixed vertices, not the canonicalized vertices. The round-trip property tests (`reduce ∘ unreduce == identity`) pass because they only touch the symmetry tables, not the engine port assignment. **The PPO main-loop `symmetry_aug_prob=0.5` survived this for >18M v1 steps only because both self-play sides see the same transform and the bias cancels** (CLAUDE.md Phase 1.5 note). The BC path has no such cancellation — labels and obs canonicalize independently of the eval-time engine state.

**Target.**
1. Extend `symmetry_tables.py` with a 9-port permutation table per D6 group element (5×2:1 + 4×3:1 = 9 port objects on the standard board).
2. Apply the full D6 transform (tiles + corners + edges + within-tile slots + **ports**) in the BC loader at training time, with `bc_symmetry_aug_prob=0.5` (BC's existing default).
3. Property tests: `reduce ∘ unreduce == identity` AND every game-rule invariant survives (port-edges still point at port-vertices that connect to outer-ring tiles; resource adjacency preserved).

**Expected impact.** +1 to +3% WR depending on BC dataset size. Stronger effect on smaller BC datasets (the 30k-game baseline per `v2_step3_bc.md` §1) than on full-PPO models.

**Do not touch the main-loop `symmetry_aug_prob` path until port permutation is independently verified.** The v1 main-loop aug works because of bilateral cancellation; flipping it on with a buggy port_perm would regress training silently. Phase B is BC-loader-only until §B.4 property tests are green.

### B.1 — Port permutation table

**File (modified)**: `src/catan_rl/augmentation/symmetry_tables.py`.

Add to `_BoardData` TypedDict: `port_vertex_pairs: list[tuple[int, int]]` (the 9 port objects' vertex anchor pairs — each port sits on an edge of the outer ring, anchoring two adjacent vertices). Extract from `board.boardGraph[px].port` per-vertex; for each port, collect its two anchor vertices.

Add to `_all_perms()`: `port: list[np.ndarray]` of length 12, each `(9,)` int64. Derivation: for D6 element `g`, the port at original index `i` with anchor vertices `(va, vb)` rotates to anchor vertices `(corner_perm(g)[va], corner_perm(g)[vb])`; find the port at this rotated anchor pair. Pinned by a brute-force lookup test in `test_port_perm_correctness.py`.

Public accessor: `def port_perm(g: int) -> np.ndarray:` mirroring `corner_perm`'s signature.

### B.2 — BC loader port augmentation

**File (modified)**: `src/catan_rl/bc/loader.py`.

The current `apply_symmetry(obs_b, action_b, mask_b, g)` call permutes `vertex_features` along the corner axis (which already correctly drags the per-vertex port one-hot). The new requirement is that BC-augmented obs **also** carries the engine-rotated port assignment — i.e., if a port at engine-vertex `v` shows up in the obs at canonicalized-vertex `corner_perm(g)[v]`, and the trained policy is queried at eval time on a state where the port is at engine-vertex `v` (unrotated), the model has seen this port both at `v` and at `corner_perm(g)[v]` during training. This is what unlocks the +1 to +3% WR.

Implementation: `apply_symmetry` is extended to accept a `permute_ports: bool = True` kwarg. When True, before the existing corner-axis permutation, the per-vertex port one-hot slice within `vertex_features` is **separately permuted via `port_perm(g)`** at the port-index level (the 9 port objects), then re-mapped onto vertices via the rotated anchor lookup. The existing tile/corner/edge axis perm runs after.

The BC dataset's `__getitem__` already calls `apply_symmetry` — no caller change needed; the default kwarg behavior is the new (correct) port-aware path.

### B.3 — Kill-switch test

**File (new)**: `tests/unit/augmentation/test_port_symmetry_killswitch.py`.

Intentionally swap two entries of the `port_perm(g)` table for some `g ≠ 0`; assert a downstream evaluation test (the engine roundtrip in §B.4) catches the corruption. This is the senior's explicit requirement: a broken port table must produce a *visible* failure, not a silent regression.

### B.4 — Property tests

**File (new)**: `tests/unit/augmentation/test_port_symmetry.py`.

- `test_port_perm_inverse_identity` — for every `g`, `port_perm(D6_INVERSE(g))[port_perm(g)] == np.arange(9)`.
- `test_port_anchor_consistency` — for every `g, i`, the port at index `port_perm(g)[i]` has anchor vertices `(corner_perm(g)[v_a], corner_perm(g)[v_b])` where `(v_a, v_b)` are the original port's anchors.
- `test_port_type_preserved` — D6 acts on the *geometry*, not on the port type; assert `board.ports[i].port_type == board.ports[port_perm(g)[i]].port_type` after rotation.
- `test_outer_ring_invariant` — port-anchored edges are outer-ring edges before AND after every rotation.

**File (new)**: `tests/integration/test_bc_loader_aug.py`.

End-to-end: with `bc_symmetry_aug_prob=1.0` (force aug every sample), draw 100 batches from a tiny mock BC dataset, assert (1) every batch's `vertex_features` port one-hot slice is consistent with the engine port layout under the sampled `g`, (2) the action's `corner` index moved through `corner_perm(g)`. Pinned to catch the "augmentation is state-only" regression that v1 codified as a correctness bug.

### B.5 — Acceptance gate

**Gate B** (compound; all pass):
1. **BC WR ablation**: BC-trained model with port-aware aug ≥ +1pp WR vs BC no-aug on the same v2 BC labeled-scenarios dataset, 200 games × 3 seeds × 2 seats, symmetrized, Wilson 95% CI clears zero.
2. **Kill-switch test passes**: deliberately broken port table is detected by the §B.4 roundtrip integration test.
3. **Phase A's `test_invariant_under_d6` still green** — port augmentation must not break the analytic scorer's D6 invariance (Phase A is the cross-validation surface for Phase B; this is the explicit dependency).

**STOP/RESUME after Gate B**: record the BC WR delta in `MEMORY.md`. If Gate B.1 fails, leave the BC loader on the legacy state-only path (which is correctness-buggy for port-sensitive policies but is the v1-validated default). Do **NOT** flip on the PPO main-loop port aug — that requires a separate ablation outside this plan's scope.

---

## Phase C (OPTIONAL meta-redirect) — ISMCTS activation OR belief-head reinforcement

**The senior's pushback**: setup-phase tweaks give +1% WR per +1% setup quality, but the training plateau is **most likely a value-learning ceiling, not a setup-quality ceiling**. If true, Phases A and B each lift WR by a few points but the plateau resurfaces — the marginal compute is better spent on the value-learning path.

**Phase C does not pre-commit to either option.** The plan surfaces the decision and proposes a one-day diagnostic to resolve which interpretation is right.

### C.0 — Diagnostic experiment (1 day)

**Question**: is the WR plateau dominated by (a) suboptimal setup picks or (b) miscalibrated value estimates mid-game?

**Method**: take the current champion. Run 1000 self-play games. For each game, record:
- (a) Setup-phase quality proxy: `analytic_score(p1_settle_1) + analytic_score(p1_settle_2)` minus same for p2. Histogram across all games where p1 wins vs loses.
- (b) Mid-game value error: at every step after setup, record `|V(s) − terminal_z|`. Aggregate by game outcome.

**Decision rule**:
- If (a) discriminates win/loss with AUC > 0.65 → setup-quality bottleneck → Phase A and B carry the load; Phase C is descoped.
- If (a)'s AUC < 0.55 but (b)'s mean-abs-error stays > 0.20 throughout mid-game → value-learning ceiling → Phase C should ship.
- If neither discriminates → policy bottleneck (action selection given correct value); Phase C's belief variant (Option C2) is more promising than ISMCTS.

The diagnostic ships as `scripts/diagnose_plateau_source.py` and writes `runs/plateau_diagnosis/<run_id>/summary.json`. Cost: ~3h wall time on M1 Pro CPU.

### C.1 (Option) ISMCTS activation

**File (audit)**: `src/catan_rl/algorithms/search/ismcts.py` — **does NOT exist in the v2 tree** (verified 2026-06-03). CLAUDE.md describes it as "shipped but not wired into rollouts" in v1 (`/Users/benjaminli/my_projects/catan_rl/src/catan_rl/algorithms/search/ismcts.py`). Activation in v2 requires either porting the v1 module OR re-implementing per `docs/plans/v2_step5_mcts.md`. **The senior's "already shipped per CLAUDE.md Phase 4" claim does not hold for v2** — this is a from-scratch implementation in the v2 codebase.

Also requires `CatanGame.copy()` — confirmed missing in v2 (`src/catan_rl/engine/game.py`). Adding it is a separate prerequisite PR scoped at ~200 LOC.

Decision: **defer to `docs/plans/v2_step5_mcts.md`'s implementation track**; this plan does not re-spec MCTS.

### C.2 (Option) Belief-head reinforcement

Push `belief_loss_weight` from 0.05 → 0.10 (or 0.15) and add the historical-league-filtered opp-action variant (existing `use_opponent_action_head=True` plus the league-filter the trainer already applies). Cheaper than ISMCTS; smaller upside.

### C.3 Acceptance gate

**Out of scope for this plan unless the team commits.** Plan surfaces the decision; commitment routes to either the v2 MCTS plan or a new belief-reinforcement plan.

---

## Dependency graph

```
Phase A
 ├─ A.1 analytic scorer + tests
 ├─ A.2 weight calibration (depends on A.1, §0.2 source ckpt)
 ├─ A.3 trainer integration (depends on A.1, A.2)
 └─ A.4 acceptance gate (depends on A.1-A.3)
        │
        └─► Phase A's analytic scorer is the cross-validation surface for Phase B
                                                                          ▼
Phase B
 ├─ B.1 port_perm table (independent)
 ├─ B.2 BC loader aug (depends on B.1)
 ├─ B.3 kill-switch test (depends on B.1, B.2)
 ├─ B.4 property tests (depends on B.1, A.1's D6 invariance test as cross-check)
 └─ B.5 acceptance gate (depends on B.1-B.4)

Phase C (independent of A, B)
 ├─ C.0 diagnostic experiment (independent)
 └─ C.1/C.2 implementation (decision-gated on C.0)
```

Phase A and Phase B are sequentially ordered (B reuses A.1's invariant test). Phase C is fully independent; the diagnostic in C.0 can run *in parallel* with A and B.

---

## Eval-harness integration

`scripts/eval_harness.py` does **not exist** in v2 (verified 2026-06-03). CLAUDE.md references it as v1 surface. This plan does NOT spec the harness; it specs the flags the harness must expose once it lands.

**Flags the harness must grow** (deferred to whichever PR ports/builds the v2 eval harness):
- `--mode setup-strength-ablation` — runs the §A.4 Gate 1 ablation (analytic vs MC setup pretrain at matched checkpoint lineage).
- `--mode port-aug-ablation` — runs the §B.5 Gate 1 ablation (BC port-aug vs no-aug).
- `--mode plateau-diagnostic` — runs the §C.0 setup-quality vs value-error split.

In the interim, each phase ships its acceptance-gate runner as a standalone script under `scripts/setup_strength/` so the gates can be evaluated without the harness in place.

---

## Risk register

| Risk | Likelihood | Severity | Mitigation |
|---|---|---|---|
| Resource-weight calibration overfits one champion's bias | Medium | High | Ship both champion-derived AND Charlesworth's tables; pick via §A.4 ablation; record decision in `MEMORY.md`. |
| `checkpoint_07390040.pt` does not load under v2 code | High | Medium | §0.2 preflight surfaces this; fallback to strongest v2 BC checkpoint for calibration. |
| Port permutation table is subtly wrong | Medium | High | §B.3 kill-switch test + §B.4 property tests; do NOT touch PPO main-loop aug until verified. |
| Lineage fork (analytic vs MC setup-head checkpoints) gets crossed | Low | High | Merge script (`scripts/merge_setup_heads.py`) takes `--scorer {mc|analytic}` and refuses cross-lineage merge. Lineage tag in checkpoint metadata. |
| Phase A WR gate fails (analytic scorer correct but no WR lift) | Medium | Low | Gate A treats this as "analytic is the new correct baseline"; the closed-form scorer + 10× speedup still merges. Phase B becomes the next intervention. |
| Phase B BC WR gate fails | Medium | Medium | Leave BC loader on the legacy state-only path; diagnose via port-perm fixture inspection; do not touch PPO main-loop aug. |
| Phase C diagnostic gives ambiguous result | Medium | Low | Diagnostic ships pass/fail thresholds; ambiguous → no Phase C commitment; phases A+B's deltas determine total roadmap value. |
| v2 ISMCTS path not yet implemented (vs CLAUDE.md claim) | High | Low | Defer to `v2_step5_mcts.md`. Phase C.1 is a *decision*, not an implementation, in this plan. |
| `CatanGame.copy()` still missing for any rollout-based phase | High | Medium | Surface in §C.0; if C.0 routes to ISMCTS, the `copy()` PR is a prereq tracked separately. |
| 1v1 ruleset drift through any code path here | Low | Critical | Plan touches NO engine code. Analytic scorer is read-only on `catanBoard`. Augmentation tables are permutations, not state mutations. Port table extends, does not modify, the existing D6 group. |
| Champion checkpoint backward-compat broken by analytic scorer trainer | Low | High | `CatanPPO.load()` is not touched. Setup-head fork is a separate file; main checkpoint untouched. |
| TensorBoard scalar renaming | Low | Low | New scalars only (`setup_analytic/*`, `bc/port_aug_*`); existing scalars under `runs/train/` preserved per CLAUDE.md rule 3. |

---

## STOP/RESUME checkpoints

| Where | What to verify | Human decision |
|---|---|---|
| **After §0 preflight gates** | Chip-layout determinism green; champion ckpt load result recorded; port-permutation gap confirmed. | OK → Phase A kickoff. FAIL chip-determinism → audit `_build_spiral_path`. FAIL ckpt load → switch calibration source to v2 BC ckpt. |
| **After §A.4 Gate A** | Symmetrized WR delta computed; wall-time 10× verified; analytic vs MC reproducibility green. | PASS all → Phase B kickoff. FAIL A.1 (no WR lift) → analytic scorer still merges as correctness fix; record in `MEMORY.md`; jump to Phase B. FAIL A.4 sanity → revert head-pretrain; debug encoder contamination before retry. |
| **After §B.5 Gate B kill-switch** | Broken port table detected by §B.4 property test in CI. | PASS → proceed to BC WR ablation. FAIL → port table derivation is wrong; do not run WR ablation. |
| **After §B.5 Gate B WR ablation** | BC WR delta computed across 3 seeds × 200 games × 2 seats. | PASS → port-aware aug becomes BC default; document delta. FAIL → leave BC loader on legacy state-only; record null result. **Do NOT flip PPO main-loop port aug.** |
| **After §C.0 diagnostic** | Setup-quality AUC, mid-game value MAE, decision-rule applied. | Routes to Phase A/B sufficiency, ISMCTS commitment, or belief-reinforcement commitment. **Open team decision.** |

---

## Open questions / decision points

1. **Resource-weight source** — **resolved 2026-06-03 via §0.2**: champion-derived option DEFERRED (no v2 ckpt available). Phase A ships dual tables: Charlesworth's prior (`charlesworth_v0`) and heuristic-derived (`heuristic_v0`). §A.4 ablation picks the winner. Champion-derived option re-evaluates when v2 PPO produces a competitive checkpoint.

2. **MC rollout count cited in this plan's prompt: 20 vs the v1 default of 50.** The v1 setup_pretrain_plan uses 50; reviewer cited 20. Either way analytic dominates first-moment estimation. Decision: ignore the discrepancy — analytic is the replacement; the historical MC count does not gate anything.

3. **Phase C diagnosis routing.** Surfaced as the explicit team decision; the diagnostic experiment in §C.0 is the resolution mechanism. Do not pre-commit.

4. **v2 eval harness landing schedule.** Phase A and B gates ship interim standalone scripts under `scripts/setup_strength/` until the harness lands. When the harness exists, retire those scripts and migrate the gates to harness flags per the "Eval-harness integration" section.

5. **Champion-checkpoint lineage**: `checkpoints/train/checkpoint_07390040.pt` is v1; v2 has its own BC checkpoint lineage per `v2_step3_bc.md`. The senior's roadmap implicitly assumed the v1 ckpt is the calibration target; if the v2 BC checkpoint clears its Gates 1+2+3 first, that becomes the analytic-scorer calibration source instead.

---

## Compute budget

| Phase | Engineering days | Compute |
|---|---|---|
| Phase A (A.1 scorer + tests + A.2 calibrator + A.3 trainer + A.4 gate) | 3 | A.2 calibration: ~3h (2000 games × ~3s/game / 8 parallel). A.4 ablation: ~2h (200 × 5 × 2 = 2000 games). |
| Phase B (B.1 port_perm + B.2 BC loader + B.3 kill-switch + B.4 property + B.5 gate) | 2 | B.5 ablation: ~1.5h (200 × 3 × 2 = 1200 games × ~3s, plus the fine-tune training of ~30 min). |
| Phase C diagnostic (C.0 only) | 0.5 | ~3h on M1 Pro CPU (1000 games + per-step value-error pass). |
| **Total (A + B + C.0)** | **5.5 days** | **~10h compute** |

---

## File scope (absolute paths, all NEW unless marked)

**New (Phase A)**:
- `src/catan_rl/setup_phase/__init__.py`
- `src/catan_rl/setup_phase/analytic_value.py`
- `src/catan_rl/setup_phase/resource_weights.py` — registry: Charlesworth hardcoded + heuristic-derived loaded from JSON
- `src/catan_rl/setup_phase/setup_trainer.py`
- `scripts/calibrate_setup_resource_weights.py` (heuristic-vs-heuristic; champion-derived deferred)
- `scripts/setup_strength/run_phase_a_ablation.py`
- `data/setup_phase/resource_weights_heuristic_v0.json` (generated by §A.2 calibrator)
- `tests/unit/setup_phase/test_chip_layout_invariance.py` ✅ shipped 2026-06-03 (§0.1 preflight)
- `tests/unit/setup_phase/test_analytic_value.py`
- `tests/unit/setup_phase/test_weight_calibration.py`
- `tests/integration/setup_phase/test_analytic_trainer.py`

**New (Phase B)**:
- `scripts/setup_strength/run_phase_b_ablation.py`
- `tests/unit/augmentation/test_port_symmetry.py`
- `tests/unit/augmentation/test_port_symmetry_killswitch.py`
- `tests/integration/test_bc_loader_aug.py`

**New (Phase C diagnostic)**:
- `scripts/diagnose_plateau_source.py`

**Modified**:
- `src/catan_rl/augmentation/symmetry_tables.py` — adds `port_perm` accessor; extends `_BoardData` / `_AllPerms`.
- `src/catan_rl/augmentation/dihedral.py` — `apply_symmetry` gains `permute_ports=True` kwarg; default-on path is the new port-aware behavior.
- `src/catan_rl/bc/loader.py` — no API change; loader picks up the new `apply_symmetry` default. Configurable `bc_symmetry_aug_prob` already present.
- `CLAUDE.md` — single line under "Active roadmap" noting analytic setup scorer + port-aware aug landed.
- `MEMORY.md` — one-line entries after each phase lands with the realized WR deltas.

---

**WAITING FOR CONFIRMATION**

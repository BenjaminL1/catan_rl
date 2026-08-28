# v2 Setup Labeling — Interactive human-label tool for setup-phase BC fine-tune

**Status**: design draft (single author, not yet panel-reviewed); implementation gated on the §0 preflight gates and on Step 3 BC having converged with Gates 1+2+3 green.

**Revision history**:
- 2026-06-01 — Original draft. Standalone interactive labeling tool that simulates 1v1 Colonist.io setup phases, captures the user's settlement-vertex + road-edge picks per snake-draft position, persists to JSONL, and exposes a converter producing `bc/loader.py`-compatible NPZ shards for a setup-only BC fine-tune of the v2 anchor.

**Preflight gate** (per `v2_design.md` §0 + carry-forward from Step 3): the labeling tool's *scaffolding* (scenario generator, persistence, UI) can ship before Step 3 BC clears its gates — the labels live forever as JSONL and are useful with or without a fine-tune. The downstream **BC fine-tune integration (§F, `bc/finetune.py`)** does *not* start until:
  - Step 3 BC has converged with Gates 1 + 2 + 3 green (per `v2_step3_bc.md` §6). The BC checkpoint becomes the warm-start anchor for the fine-tune.
  - **Minimum yield gate**: ≥ 200 labeled scenarios in `data/labels/setup/v1/scenarios.jsonl`. Below this, the labels are used **validation-only** (held-out top-1 setup-agreement metric); BC fine-tune is not invoked. See §6 acceptance gate + §STOP/RESUME.

This doc is the planning equivalent of `v2_step3_bc.md` / `v2_step4_ppo.md` / `v2_step5_mcts.md` — it specifies what gets built, how it's tested, what numbers count as success, and where the risks are. The motivating problem and scope come from the (removed) v1 Monte-Carlo setup-pretrain plan (the v1 Monte-Carlo-only ancestor of this idea): the setup phase has high-SNR labels available cheaply if a strong human can supply them, and the v2 BC anchor benefits disproportionately from setup-phase signal because all subsequent gameplay is downstream of those four picks.

## Inputs

- v2 engine: `catanGame(render_mode=None)` from `src/catan_rl/engine/{game.py, board.py, player.py, dice.py}`. Headless constructor, used by both the scenario generator and the JSONL→NPZ converter.
- Obs encoder: `src/catan_rl/policy/obs_encoder.py` — the canonical 10-key obs producer that the BC fine-tune will consume. The converter re-runs this on each reconstructed state.
- Action-mask module: `src/catan_rl/env/masks.py:compute_action_masks(game, acting_player, env_state, vertex_to_idx, edge_to_idx)` — the standalone function the BC pipeline already uses. Reused at click-handling time (UI legality check) AND at NPZ conversion time (per-row mask field). This is the single source of truth for "what is a legal pick at this state"; the UI must not duplicate the logic.
- `BcDataset` interface from `src/catan_rl/bc/loader.py` — the 10 obs keys (`_OBS_KEYS_FLOAT` + `_OBS_KEYS_INT`) and 12 mask keys (`_MASK_KEYS`, re-exported from `policy/obs_schema.MASK_KEYS`) the converter must emit.
- 1v1 Colonist.io ruleset (15 VP, no P2P trade, 9-card discard, Friendly Robber, StackedDice persistent Karma) — see `docs/1v1_rules.md`. The labeling tool is **read-only** w.r.t. these rules; it never overrides them.
- Snake draft order: P1 settle+road → P2 settle+road → P2 settle+road → P1 settle+road. Standard Colonist.io.
- v1 setup-pretrain ancestor (informational, not load-bearing): `/Users/benjaminli/my_projects/catan_rl/the removed v1 setup-pretrain plan` and `/Users/benjaminli/my_projects/catan_rl/src/catan_rl/rl/setup/`. The Monte-Carlo rollout heuristic is **not** ported — humans are the label source here, not MC.

## Outputs

- `data/labels/setup/v1/scenarios.jsonl` — append-only raw labels. One JSON object per line. **The durable artefact**; schema-versioned so future obs-schema changes do not invalidate the data.
- `data/labels/setup/v1/sessions/<uuid>/manifest.json` — per-session metadata (start/end time, labeler id, scenario count). Per-scenario `state.pkl` checkpoints for resume-on-crash.
- `data/bc/human_setup_finetune/{manifest.json, shard_*.npz}` — converter output, `BcDataset`-compatible shards.
- `runs/bc/v1_human_finetune/<run_id>/{best.pt, scalars/}` — fine-tune outputs (TensorBoard scalars + best checkpoint).
- `runs/eval_setup_agreement/<run_id>/agreement.json` — held-out 20% val: BC top-1 match against the user's labels per snake-draft position.
- Acceptance criterion (§6) gates promoting the fine-tuned checkpoint to the Step-4 PPO anchor's BC warm-start.

---

## 0. Preflight gates (block labeling kickoff)

Two checks. Both pass or labeling does not start. This is the analogue of `v2_design.md` §0 for the labeling effort; it calibrates the plan against measurement, not rhetoric.

### 0.1 — Scenario-determinism probe

**Question**: given the same `(game_seed, draft_position, prior_picks)`, does `scenario_gen.py` produce a bit-for-bit identical board state and identical `(legal_settlement_corners, legal_road_edges)` masks? If not, the JSONL is unreplayable and the converter cannot reconstruct the obs the user actually saw.

**Method**: generate 100 scenarios with seed 42, draft_position uniformly drawn from {1,2,3,4}. Pickle each scenario. Regenerate the same 100 scenarios from the same seeds. Assert byte-identity on the pickled state and assert mask equality via `np.array_equal`.

**Decision rule**: pass iff all 100 byte-identical. **Fail**: audit `catanGame.__init__` for any uncontrolled RNG (`time.time()`, `os.urandom`, default-arg-mutable). The v2 engine's `catanGame(render_mode=None)` is intended to be deterministic given the seed argument; this gate proves it before we commit any labels.

### 0.2 — UI click → vertex/edge mapping pin

**Question**: does the UI's click handler map screen coordinates to the same vertex/edge IDs the engine uses? Off-by-one or coordinate-system mismatch silently produces wrong-label data and is the #1 historical bug for hex-board UIs.

**Method**: hand-write a fixture that lists all 54 vertex centroids and all 72 edge midpoints in the rendered board's pixel coordinates. For each, simulate a click at that pixel. Assert the UI returns the corresponding vertex/edge index. Then jitter each click by `±15 px` (smaller than the visual radius of a vertex) and assert the same ID is returned. **Catches**: coordinate origin (top-left vs center), Y-axis flip, hex-orientation (pointy-top vs flat-top), pixel scale.

**Decision rule**: pass iff all 54 + 72 = 126 centroid clicks map to the correct IDs AND all jittered clicks map to the same ID as the centroid. **Fail**: fix the coordinate transform; rerun.

---

## 1. UI tech decision

**Decision**: **pygame**. Locked.

**Rationale** (the user wants this shipped fast; the comparison was explicit):

| Option | Build cost | Visual quality | Labeling throughput target (1-2 min/scenario) | Click handling |
|---|---|---|---|---|
| ASCII / CLI | 0.5-1 day | Poor — text grid for a hex board makes "evaluating the layout" slow and error-prone | **Fails the throughput target** — typing vertex IDs from a printed list is slower than clicking | Type vertex ID; no spatial intuition |
| HTML + Flask + SVG/Canvas | 3-5 days | Best | Meets target | Mouse-click on SVG; well-supported |
| **Pygame** | **2-3 days** | **Acceptable** — existing `src/catan_rl/gui/` renderer can be adapted | **Meets target** | Mouse-click; existing renderer has the vertex/edge centroid math |

The decisive factor: `src/catan_rl/gui/` (v2-ported, currently used for the human-playable smoke) already has a working hex renderer with the 54-vertex / 72-edge pixel-coordinate math. Reusing that math via a thin adapter is ~1 day of work; rebuilding the same math in SVG/Canvas is ~2-3 days. Pygame wins on build cost without losing the visual quality required for the throughput target. The CLAUDE.md rule 8 ban on `gui/` imports applies only to RL paths (`bc/`, `policy/`, `env/`, `ppo/`, ...); `labeling/` is outside that ring and is *explicitly allowed* to import from `gui/`.

**Carry-forward**: if the user labels > 5 scenarios at consistently > 3 min each (the §0 throughput sanity), reassess. **AS BUILT** the strategy-archetype categories were removed from the flow entirely (owner decision, 2026-08): the tool asks for a settlement + a road and nothing else, so a scenario costs two clicks and a submit.

---

## 2. Opponent's prior picks source

**Decision**: **(c) user labels both sides of every draft**. Locked.

**Rationale**:
- (a) heuristic prior picks: the heuristic's setup pip+diversity score is the v1 `heuristicAIPlayer`'s opening logic. It's the *baseline we're trying to beat with this data*. Training fine-tune labels conditioned on prior heuristic picks would teach the policy "given a heuristic opener, here is the human best-response" — which is the wrong distribution for self-play.
- (b) user-supplied "human-style opponent library": requires the user to author a stable set of opponent setup patterns. Real effort, plus introduces a second labeling decision (which pattern to use this round) before the labeling can even start.
- (c) user labels both sides: the user *is* the only top-level human player available. By labeling both sides, the captured data is top-vs-top play across the full snake draft. The pick 2 / pick 3 scenarios let the user demonstrate **denial logic against their own prior pick** — which is the strongest possible supervision signal for setup adversarial reasoning.

Side effect of (c): every "scenario" is one of the four snake-draft positions, and a full draft produces four scenarios. The user labels them in order — pick 1, pick 2 (denial against own pick 1), pick 3 (own pick 2 just-placed), pick 4 (own pick 3 just-placed). The session manager (§3.B) tracks this so the user never sees a pick out of order.

**Carry-forward to dataset semantics**: every row in `scenarios.jsonl` is from the perspective of one player at one draft position. The `acting_player` field (1 or 2) is recorded explicitly so the converter knows which obs to encode.

---

## 3. Storage format

**Decision**: **JSONL at the labeling layer, NPZ via a converter for BC training**. Locked.

**Rationale**:
- JSONL is human-readable, atomic-append-friendly (no schema migration at write time), trivially `git diff`-able for spot-checking, and survives schema drift (every row has `schema_version: int`).
- NPZ is what `bc/loader.py` consumes. Going JSONL → NPZ at conversion time means the obs schema can change later (Step 4 might add an obs key) and we re-run the converter without re-labeling.
- The cost of the indirection is one extra script (`scripts/convert_labels_to_bc_shard.py`); the benefit is decoupling label-time from training-time schema.

**JSONL row schema (v3 — current)**:

```json
{
  "schema_version": 1,
  "scenario_id": "<uuid>",
  "session_id": "<uuid>",
  "labeled_at": "2026-06-01T15:30:00Z",
  "labeler_id": "<env LABELER_ID>",
  "game_seed": 12345,
  "draft_position": 1,                    // 1..4 in snake-draft order
  "acting_player": 1,                     // 1 or 2
  "prior_picks": [                        // empty for draft_position==1
    {"player": 1, "settlement_vertex": 17, "road_edge": 30}
  ],
  "settlement_vertex": 23,                // user's pick
  "road_edge": 45,                        // user's pick
  "decision_time_ms": 47200,              // wall-clock between scenario shown and submit
  "notes": "",                            // optional, ≤ 200 chars
  "quality_flag": "",                     // "fast" when decision_time_ms < 15000
  "source": "tool",                       // v2: "tool" (labeling UI) | "game" (D3 record export)
  "ruleset": "R0",                        // v2: the epoch the label is replayable under
  "replay_of": null,                      // v3: scenario_id this row re-labels (D0 replay), else absent
  "scorer_version": "v1",                 // v3: the scorer live at label time (reveal sessions only)
  "scorer_top1": 23,                      // v3: the scorer's top-1 settlement vertex
  "scorer_rank_of_pick": 1,               // v3: 1-based rank of the owner's pick under the scorer
  "agree": true,                          // v3: scorer_top1 == settlement_vertex
  "reveal_mode": "reveal",                // v3: "reveal" only; --no-reveal rows carry NONE of these five
  "pick_clarity": "clear"                 // v3: the OWNER's tag, "clear" | "close"; written in BOTH arms
}
```

(`schema_version` is `3` on rows written today. Every v2 and v3 field is OPTIONAL
and filled at READ time. The six scorer/replay defaults are all `None`, never
`False`/`""`: `agree=False` on a pre-v3 row would inject a phantom disagreement
into the D4 gate, and a second falsy spelling of `replay_of` would invite an
`is not None` check to drift into a truthiness check. `pick_clarity` is the one
exception — the spec fixes its legacy reading as `close`, the conservative side,
so a row whose labeler never gave a tag can never be pulled into D4's strictness
bar on `clear` picks — top-1 at a point estimate ≥ 0.70 AND a Wilson lower bound
≥ 0.50, over at least 10 tagged picks.)

**The two submit keys.** `S` — the pre-existing submit key — submits tagging the
pick "close call"; `B` submits tagging it "clear **best**". Two keys rather than
a prompt because the tag is paid 150+ times and a modal question would be
answered carelessly. `S` keeps the CONSERVATIVE tag deliberately: `close` is the
reading the spec fixes for untagged rows, and only `clear` picks are held to
D4's two-clause top-1 bar, so a reflexive press of the key the owner already has in
muscle memory from 292 labels must not silently populate the strict subset with
close calls. Asserting "clear best" costs one deliberate, unfamiliar keystroke.

The tag is the OWNER's statement about the position, not the scorer's about the pick, so it is
written in the `--no-reveal` control arm too — D4 reads the `clear` strictness
bar there as well, and a tag that only existed in the reveal arm would put that
bar and the anchoring control in conflict.

**v3 modes** (spec `setup-scorer-and-blind-reveal`):

| Mode | CLI | Rows written | Manifest |
|---|---|---|---|
| Normal | (default) | no v3 fields unless a scorer is loaded | `reveal_mode: "reveal"`, `scorer_version: null` |
| Blind-then-reveal | `--scorer-weights <path>` | all five scorer fields (+ `pick_clarity`) | `reveal_mode: "reveal"`, `scorer_version: "<v>"` |
| Anchoring control | `--no-reveal --scorer-weights <path>` | **none** of the five (but `pick_clarity` yes) | `reveal_mode: "no_reveal"`, `scorer_version: "<v>"` |
| Self-consistency replay (EXCLUSIVE) | `--replay-session <id>` | `replay_of: "<scenario_id>"` | `replay_of_session: "<id>"`, `replay_boards: 0` |
| Folded replay (MIXED) | `--replay-boards N [--replay-session <id>]` | `replay_of` on the folded boards ONLY | `replay_of_session: "<resolved id>"`, `replay_boards: N` |

`--no-reveal` REQUIRES `--scorer-weights`. Without one there is no version to
stamp, `gate.fresh_exam_picks` cannot resolve `scorer_version` and drops every
pick — a whole control session contributing 0% toward the ≥20% bar with no error
anywhere. The CLI refuses the combination up front.

**`--scorer-weights` accepts EITHER artifact kind** (`pooled_fit.load_artifact`):
the static one the reveal overlay needs, or the per-position POOLED head V4-D3
freezes for ladder rungs 1-2 (`data/setup_phase/scorer_weights_v2.json`). A
pooled artifact carries a settlement head only — no road head — so it is
accepted with `--no-reveal` and REFUSED in reveal mode rather than ringing half
an opinion on the board. That is not a restriction on the deciding exam: V4-D3
labels Tier 2 `--no-reveal` by construction. Without this the frozen primary
would be a file no session could stamp, which is a freeze that delivers
nothing.

`--replay-session` REFUSES `--scorer-weights`, for the mirror-image reason. D0 is
an owner-vs-**owner** measurement; a post-submit reveal during a replay anchors
the owner on the scorer mid-measurement, which is the exact contamination D3's
`--no-reveal` control exists to detect, applied to the one number every later bar
is read against. The CLI refuses that combination up front too.

**`--replay-boards N` is the MIXED mode D0's last clause asks for** — "the
ceiling estimate is extended by folding ~5 replay boards into future sessions".
N boards from a past session are re-presented inside an otherwise NORMAL
sitting; the rest of the session is fresh boards from the usual master-seed
sequence. It is compatible with `--scorer-weights`, unlike the exclusive mode,
because the reveal is suppressed per-board rather than per-session:

- **Folded boards come FIRST**, then the fresh sequence. Nothing later in the
  sitting — a reveal above all — can then anchor the measurement, and the
  owner's knowledge state on those boards matches the exclusive sessions the
  banked 35% was measured in, so the folded number extends that estimate instead
  of being a differently-conditioned second one. Folding burns no seed offsets:
  the fresh sequence still starts at `master_seed + 0`.
- Folded boards are **FORCED-ORIGINAL**, exactly as the exclusive mode is, so
  all four of their positions are identical to the first sitting.
- Folded rows carry `replay_of` and therefore **carry no scorer fields, get no
  overlay, and reach neither `fit.training_rows` nor `gate.fresh_exam_picks`**.
  `session.submit` raises if a caller passes `scorer_fields` for one. Fresh rows
  in the same session reveal and count normally.
- **Auto-choice** when `--replay-session` is omitted: the most recent session
  whose manifest has an `end_time` and which holds at least N boards of ORIGINAL
  (non-`replay_of`) rows, ties broken by higher `session_id`. `end_time` skips a
  session still being appended to; the originals-only filter stops folding from
  chaining a re-label onto a re-label once folding is routine.
- It refuses up front (before pygame boots) when N exceeds the source's board
  count, when no eligible past session exists, and when N is negative.
- Known, unavoidable caveat: suppressing the reveal is a post-submit tell, so on
  a folded board the owner learns it was a replay after their first pick. The
  front-loaded ordering is what keeps that from contaminating the comparison
  with the banked number; worth a line in the consistency report once the folded
  n starts accumulating.

**A replay board gets a post-submit NOTICE, not a reveal** (spec
`setup-scorer-v4-and-deciding-exam`, V4-D0's replay clause — the
`--replay-boards` clarity-tagged self-consistency session). `LabelingUIState`
has a third post-submit phase, `PHASE_REPLAY_NOTICE`, reached ONLY from
`submit` and only after `session.submit` has returned — the same structural
guarantee `PHASE_REVEAL` has. It renders exactly:

> `replay board — your new pick was recorded; the draft advances with your original`

Two facts were previously invisible: the reveal is suppressed (D0
anti-anchoring) and the draft advances FORCED-ORIGINAL, so the owner's pick
does not appear on the next board. The notice carries **no scorer payload** —
`_scorer_payload` still returns `None` on a replay board — so the suppression
survives the explanation of it. SPACE dismisses it; clicks do not, and `undo`
stays inert there exactly as it does on the reveal.

**The reveal shows probabilities, on the board it graded.** The overlay prints
the scorer's masked-softmax top-3 with their probabilities plus the probability
it put on the owner's own pick — a distribution reads as the near-tie D0
measured, where a bare top-1 reads as an assertion. It is painted against
`LabelingUIState.reveal_scenario`, the scenario captured BEFORE `session.submit`
advanced the snake draft; drawing it against the session's current scenario
would put the scorer's rings on the position the owner is about to label, which
is not a display bug but exactly the anchoring D3's control exists to detect.

**Three grading modes, and a two-tier exam** (spec
`setup-scorer-v4-and-deciding-exam`, V4-D3). `gate.evaluate_gate` takes
`exam_mode`:

| Mode | Grader | `gate_eligible` | `kill_bar.basis` |
|---|---|---|---|
| `stamp` (DEFAULT) | the scorer version live at label time (D6) | true | `label_time_stamped_picks` |
| `blind_forward` | ONE candidate artifact, fitted WITHOUT these picks | true | `blind_forward_picks` |
| `retrospective` | the same, and `passes` is FORCED false | **false** | `blind_forward_picks` |

`stamp` is the default, so every pre-V4 call is byte-for-byte what it was.
`blind_forward` records an amendment to D6: it keys `relational_weights` by the
CANDIDATE artifact's version rather than by the label-time stamp. D6's rule
exists to stop a pick being graded by a scorer fitted ON it; a candidate fit on
the PRE-EXAM rows alone was not, and in these modes there is exactly one grader,
so a label-time key would name a scorer that graded nothing.

`retrospective` is **Tier 1** — kill-only and selection. The 279 fresh picks are
the corpus the v4 features were mined from and the ladder was designed against,
so a pass there is uninformative in the direction that matters. Leakage biases
toward passing, which is exactly why a KILL is still trustworthy and why a
RANKING under common leakage survives. Every retrospective report prints the
measured optimism of the fit channel alone (+0.0633 nats / +3.5 pp clear top-1,
with zero new features), and no number from one may be cited as an exam result.
**Tier 2** is the deciding exam: one new `--no-reveal` session of >= 200 picks,
labeled AFTER the primary candidate's artifact is frozen and its sha recorded.

Two report fields exist so a reader cannot mistake an absence of evidence for
evidence of absence:

- `anchoring_control.divergence_status` is three-valued —
  `untestable_single_arm` whenever the two D3 arms could not be COMPARED. That
  is one arm present, **or an arm too small to form a paired block** (fewer than
  2 picks): the status is derived from the very paired blocks the CI-overlap
  test consumes, so the two stay in lockstep rather than keying on mere arm
  presence. A bare `arms_divergent: false` on such a set is vacuous and reads
  exactly like the reassuring case where two arms WERE compared and agreed. The
  `arms_divergent` KEY is kept beside it for continuity with the pre-V4 reports,
  but on an uncomparable set its value is `null`, never `false`.
- `clarity_by_position` breaks both clarity bars out per draft position
  (the D4 failure read 66.7 / 25.0 / 29.4 / 42.1%). It is a **diagnostic**: the
  bar is still read on the pooled subset, because four per-position bars would
  be four chances to fail a gate that was pre-registered with one.
- `relational_weights_status` says WHY a `relational_weights` block is the
  shape it is, per graded version: `read_from_fitted_scorer`,
  `published_by_candidate`, `source_present_but_no_whitelisted_column`, or
  `unpublished_no_source`. An empty `{}` has three causes and a committed
  report cannot be re-interrogated later — "this candidate published nothing"
  and "it published its weights and none are relational" are different facts.
  EVERY candidate publishes a weight source: a pooled head publishes its SHARED
  component with a note saying so, and a STATIC head — which has exactly one
  weight vector — publishes that vector unannotated. So `unpublished_no_source`
  names a genuinely sourceless grade, never a static primary whose picks were in
  fact graded with the very numbers it withheld.

**A `v2d` artifact cannot grade a pick statically.** The draft-search rung's
frozen weights are the search's BEAM PRIOR: they order which children get
expanded, and the quantity the exam grades is the backed-up
`CHARLESWORTH_V0` leaf that `draft_search.root_scores` produces. Scoring that
head directly measures a different model and reports the answer as the
candidate's. `SetupScorer.refuse_static_grading` raises
`DraftSearchArtifactError` on any artifact stamped `v2d` OR carrying a
`draft_search` provenance block (either signal alone keeps the refusal on), and
it is called from `SetupScorer.score_vertices_for`, `fit.settlement_grades` and
`gate.evaluate_gate`. The search rung still enters the gate normally, through
`candidate_grades`. The first cut carried a provenance *note* saying the same
thing; a note does not raise. It also folded the ROOT-softmax temperature into
the beam prior's LOGIT weights — a scale mismatch on top of the wrong model —
and the freeze step now publishes it as `draft_search.root_temperature`, an
explicit field of the search configuration, with
`temperature_folded_into_weights: false`.

`corpus.pre_exam_rows` is the exact complement of `corpus.fresh_exam_picks`
within the non-replay rows, and both live in `setup_phase/corpus.py` rather
than in `gate.py` — `gate` already imports `fit`, so a fit-side import of
`gate` would close the loop. `scripts/fit_setup_scorer.py --corpus pre-exam`
is the CLI door; `--corpus all` is the default and the identity.

The control arm is deliberately identified by a `session_id` join against the
manifest rather than by a row field, because "carries no scorer fields" is the
invariant (acceptance criterion 4) — `setup_phase.gate.session_metadata` does
that join and also recovers the scorer version the control picks must be graded
against.

**Replay is FORCED-ORIGINAL.** A replay session records the owner's NEW pick but
advances the draft with the ORIGINAL pick, so all four decision points are the
identical positions they were the first time. A free replay diverges after pick
1, which silently makes picks 2-4 non-comparable — and picks 2-4 are exactly
where the owner's edge over u500 lives.

**Three named estimators, because the corpus holds two kinds of re-label.**
`labeling/consistency.py` never publishes a bare rate; every report states the
estimator that produced it, its bias direction, and all three overall rates side
by side under `estimators`:

| Estimator | Pairs on | Bias | On the live 615-row store (2026-08-27) |
|---|---|---|---|
| `linked` | `replay_of` | none — forced-original, every pick is the same position | **32/44 = 72.7%**, Wilson [58, 84] (session `1c49177d`, 2026-08-24) |
| `free_replay` | `(game_seed, draft_position)` alone | DOWNWARD on picks 2-4 (a free replay diverges after a disagreement) | **7/20 = 35%**, Wilson [18, 57] |
| `same_position` | the above, filtered to identical `prior_picks` | UPWARD; cannot reach position 4 (selects on the outcome) | **6/8 = 75%** |

All three re-verified on the live store on 2026-08-27; `free_replay` and
`same_position` read exactly what they read on the 292-row store, because the
rows they pair on have not changed.

`free_replay` is the estimator the **banked D0 RESULT** was computed with —
session `553464b8` predates `replay_of`, so it is a free replay of `4905bb4b`,
and `--estimator free_replay` reproduces 7/20 = 35% / pos1 4/5 → pos4 0/5 /
road 3/7 exactly. **The `linked` cell is no longer `n = 0`**: the 2026-08-24
clarity-tagged replay session wrote 44 `replay_of` rows, so `--estimator auto`
(the default) now resolves to **`linked`** and the CLI's headline is
**32/44 = 72.7%**, NOT the banked 35%. Any citation must therefore carry the
estimator name: the two numbers are different estimators on different rows,
and the `linked` figure is not clear-restricted (only 1 of its 44 source rows
was `clear`-tagged), so it does not retire the banked ceiling. `auto` never
falls back to `same_position`: a 75% headline where the
ratified ceiling is 35% would invite exactly the wrong recalibration of the
bar structure D0 exists to set. Road agreement is
reported as `road_given_same_settlement`: a setup road must be incident to the
settlement just placed, so a road compared across two different settlements is a
comparison across two different legal sets, not a labeler-noise measurement.

**`replay_of` means ONE thing, and stays that way** (spec
`miss-review-and-clarity-ceiling` D5). `pair_replay_rows` — and therefore the
`linked` estimator — pairs on `replay_of` and on nothing else. Its published
bias string asserts *"unbiased: forced-original"*, which is true only of rows
written by `--replay-session` / `--replay-boards`, where the draft is advanced
with the ORIGINAL pick and no reveal overlay is ever assigned. A future
re-presentation mode with different semantics — a reveal-exposed review pass,
say — must therefore carry a DISTINCT field (`review_of`, or `replay_kind`)
rather than reuse this one, and `pair_replay_rows` must keep defaulting to
D0-protocol rows only. A second field is cheaper than an honest widening of
`linked`: absorbing 32 reveal-exposed rows into the 44 D0 pairs would leave the
pool 76% contaminated while still publishing "unbiased". The rule is pinned by
`tests/unit/labeling/test_replay_and_v3_store.py::TestConsistencyArithmetic::test_a_review_only_link_is_NOT_absorbed_into_the_linked_pool`.
The `miss-review` viewer avoids the question entirely by writing no label row.

Replay rows are IDENTIFIABLE to both downstream consumers by identity (the
`replay_of` link), but only one of them excludes on it. The scorer fit
(`setup_phase.fit.training_rows`) drops them outright: a replay is only
informative when the owner picks differently, so keeping it would train on the
same `(game_seed, draft_position)` twice with contradictory targets. The BC
shard converter (`labeling.to_shard.convert`) does NOT — it defaults to `keep`
and warns loudly instead. The next paragraph is why the two defaults differ.

**Two consumers, two defaults, one implementation.** The shared arithmetic lives
in `labeling/dedup.py` — what counts as a replay, which `(game_seed,
draft_position)` pairs repeat, and how `keep` / `refuse` / `first-labeled`
resolve them. It is in `labeling/` and not in `setup_phase/` on purpose: `bc`
consumes `to_shard`, so putting the shared rule in the scorer package would make
`bc` depend on the scorer to find out what a duplicate row is.

The two consumers then choose differently, and both choices are deliberate:

- The **scorer fit** (`setup_phase.fit.training_rows`) keeps D0's STRICT
  exclusion — replay rows never train, and an un-annotated duplicate is
  `refuse`d unless the caller passes `--on-duplicate first-labeled`, which is
  stamped into the artifact's provenance. `keep` is not even an accepted fit
  policy.
- The **BC shard converter** (`labeling.to_shard.convert`) defaults to `keep`,
  which is what it has always done: every row reaches the shard. When replays or
  duplicates are present it emits a LOUD `DuplicateLabelWarning` naming the
  counts and pointing at the fine-tune slice, because which of two contradictory
  labels for one position should teach the network is a **fine-tune** decision
  (spec `setup-labeling-and-champion-finetune`), not a scorer slice's. Callers
  who want the fit's rule opt in with `--duplicate-policy refuse` /
  `first-labeled`. Either way the manifest records `duplicate_policy`,
  `n_duplicate_rows_dropped` and `n_replay_rows`, so a shard can always say what
  it did.

**Fitting the scorer for the first time.** The live corpus contains that
pre-`replay_of` free replay, so the default `refuse` fires on it — that is the
guard working, not a bug. The first run is therefore:

```bash
python scripts/fit_setup_scorer.py \
    --labels data/labels/setup/v1/scenarios.jsonl \
    --out data/setup_phase/scorer_weights_v1.json \
    --version v1 \
    --on-duplicate first-labeled
```

`--on-duplicate first-labeled` keeps the earliest label for each repeated
position and is recorded in the artifact's provenance, so the choice is
auditable rather than implicit. Run it WITHOUT the flag first: the refusal names
the offending positions, and seeing them is how you decide whether
`first-labeled` is the right answer this time. Once a `--replay-session` run has
happened, its rows carry `replay_of` and are excluded by identity, so the flag
stops being needed for them.

**AS BUILT** — the `"archetype"` field is gone (owner decision, 2026-08). It was never read by `to_shard.py` or by `bc/**`; it was UI/store metadata only. New rows simply omit the key and it is no longer in `store._REQUIRED_FIELDS`. Rows already on disk still carry it and still load — the file is never rewritten and `load_scenarios` passes the extra key through verbatim (pinned by `test_store.py::test_legacy_archetype_row_still_loads_and_new_row_omits_it`). No `schema_version` bump: a field that stopped being WRITTEN is not a field whose meaning changed, and every consumer already ignored it.

Schema versioning: bumping `schema_version` triggers a migration step in `labeling/store.py:load_scenarios`. v1 → v2 was exactly that — append-only field additions (`source`, `ruleset`), no rewrite of the file on disk; v2 → v3 is the same shape again (`replay_of` + the five reveal fields). Field removals require a major-version bump and an explicit migration script.

---

## 4. Data directory layout

```
data/labels/setup/v1/
├── scenarios.jsonl                       (raw labels, append-only)
└── sessions/
    └── <session-uuid>/
        ├── manifest.json                 (start/end time, labeler, count)
        └── inflight_state.pkl            (current scenario state, for crash-resume; cleared on session end)

data/bc/human_setup_finetune/
├── manifest.json                         (BcDataset-compatible)
└── shard_*.npz                           (256 MB shards per bc/dataset.py convention)

runs/bc/v1_human_finetune/<run_id>/
├── best.pt                               (fine-tune checkpoint)
└── scalars/                              (TensorBoard)

runs/eval_setup_agreement/<run_id>/
└── agreement.json                        (top-1 match metrics)
```

The `v1/` segment in the `data/labels/setup/v1/` path is the schema family, not a session version. If a major schema change ships, it becomes `data/labels/setup/v2/`; the old `v1/` directory stays valid and the converter dispatches by directory.

---

## 5. Mask reuse policy

**Single source of truth**: `catan_rl.env.masks.compute_action_masks(game, acting_player, env_state, vertex_to_idx, edge_to_idx)`. The UI calls this at click time; the converter calls this at NPZ-write time. They cannot diverge — both code paths import the same function.

**UI-side check**: when the user clicks a vertex, the UI calls `compute_action_masks(...)`, reads `corner_settlement` (during settle phase), and accepts the click iff the corresponding index is non-zero in the mask. Illegal clicks are rejected with a visual "denied" cue (red flash on the clicked vertex), not a popup; popups break flow at 1-2 min/scenario throughput.

**Converter-side check**: the NPZ row's per-row mask dict is exactly what `compute_action_masks` returned at that state. This means the BC fine-tune's loss-relevance buffer (`CatanActionHeads.head_relevance`) sees the same mask shape as the rest of the BC pipeline; no special-casing setup-phase rows downstream.

---

## 6. Optional justification field

**Decision**: include `notes: str` (default `""`, length-capped at 200 chars). UI does **not** require it (zero-friction default). Locked.

**Rationale**:
- The user has noted in past sessions that uncertain decisions are worth flagging for re-review. A free-text field at zero default-friction is the right shape.
- 200-char cap is a small enough limit that it never expands JSONL row size meaningfully (max ~250 bytes per row even with the note populated).
- The cap also caps the implied review cost: a 200-char note is ~30 seconds to read on later spot-check; longer would invite labeling-style essays the user will not actually re-read.

---

## A. Scenario generation (`src/catan_rl/labeling/scenario_gen.py`)

**Surface**:

```python
def generate_scenarios(
    n_scenarios: int,
    seed: int,
) -> Iterator[Scenario]:
    """Yield n_scenarios snake-draft scenarios, deterministic given seed."""

@dataclass(frozen=True)
class Scenario:
    scenario_id: str           # uuid
    game_seed: int             # the catanGame seed; reproduces board state
    board_state: bytes         # pickled catanGame at the moment of decision
    draft_position: int        # 1..4
    acting_player: int         # 1 or 2
    prior_picks: list[Pick]    # length == draft_position - 1
    legal_settlement_corners: np.ndarray  # bool (54,)
    legal_road_edges: np.ndarray          # bool (72,) — after settle decided
```

**Behavior**:
- One `catanGame` instance per scenario seed. Walk the snake draft (P1→P2→P2→P1) advancing the engine state at each step. At each user-decision point, yield a `Scenario` capturing the *current* state.
- `legal_settlement_corners` comes from `compute_action_masks(...)`'s `corner_settlement` field.
- `legal_road_edges` is computed *after* the user picks the settlement — the converter and the UI both re-call `compute_action_masks(...)` with the post-settlement state. The yielded scenario carries the pre-settlement mask only; the post-settlement edge mask is computed at click time.
- Determinism invariant: `list(generate_scenarios(N, seed=k)) == list(generate_scenarios(N, seed=k))` byte-for-byte. Pinned by `tests/unit/labeling/test_scenario_gen.py::test_determinism`.

**Implementation note**: snake-draft state-advancement happens by *replaying* the prior picks back through the engine via `player.build_settlement(vertex)` + `player.build_road(edge)` — the same path the BC dataset uses, NOT a special "setup-only" code path. This guarantees the obs the user sees at pick 2 is identical to the obs the policy will see at deployment.

---

## B. Session manager (`src/catan_rl/labeling/session.py`)

**Surface**:

```python
class LabelingSession:
    def __init__(self, session_dir: Path, labeler_id: str) -> None: ...
    def start(self) -> None: ...
    def current_scenario(self) -> Scenario | None: ...
    def submit(self, settlement_vertex: int, road_edge: int,
               notes: str = "", decision_time_ms: int = 0) -> None: ...
    def skip(self) -> None: ...
    def quit(self) -> None: ...
    def resume(self) -> bool:
        """If session_dir has an inflight scenario, restore it. Return True if resumed."""
```

**Behavior**:
- On `start()`: writes `manifest.json` with `session_id, start_time, labeler_id, scenarios_completed=0`. Lazily generates scenarios via `scenario_gen.generate_scenarios(seed=<derived from session_id>)` — no upper bound; the generator yields indefinitely.
- On `submit(...)`: writes the scenario row to `scenarios.jsonl` via `store.append_scenario` (atomic), bumps `scenarios_completed`, clears `inflight_state.pkl`, advances to next scenario.
- On `skip()`: same as submit but writes nothing to JSONL (skipped scenarios are not labeled, not failures).
- On `quit()`: writes `end_time` to manifest, removes `inflight_state.pkl`, returns. The session ends cleanly.
- On `resume()`: if `inflight_state.pkl` exists, unpickles, restores current scenario index. Used for crash recovery — the user re-launches and sees the same scenario they were on.

**Session sizing**: **unlimited; session runs until the user explicitly quits.** The user has indicated they label faster than the 1-2 min/scenario design target and wants self-paced sessions. The UI displays scenario count + session elapsed time so the user can self-monitor; there is no hard cap. Configurable via `configs/labeling.yaml` if a per-session cap is ever wanted (default: no cap).

**Labeler identity**: `LABELER_ID` env var, default `"unknown"`. Recorded per scenario so multi-labeler datasets can be sliced later (out of scope for v1 — single user).

---

## C. UI layer (`src/catan_rl/labeling/ui.py`)

**Pygame implementation**. Layout:

```
+------------------------------------------------------------+
|  Scenario #X     |  Pick 2 of 4  |  Session timer: 04:31  |  Top bar
+------------------------------------------------------------+
|                                                            |
|              [Hex board, ~600x600 px]                     |  Center
|              Legal vertices: solid green dots             |
|              Illegal vertices: faint gray                 |
|              Prior picks: solid blue (P1) / red (P2)      |
|                                                            |
+------------------------------------------------------------+
|  Notes: [_________________]                              |  Bottom bar
|  [Submit (S)]  [Skip (K)]  [Undo (U)]  [Quit (Q)]        |
+------------------------------------------------------------+
```

**State machine per scenario**:

```
SHOW_SETTLEMENT_PICK
  ↓ (click on legal vertex)
SETTLEMENT_PICKED → recompute edge mask via compute_action_masks(...)
  ↓
SHOW_ROAD_PICK (settlement highlighted, adjacent legal edges highlighted)
  ↓ (click on legal edge)
ROAD_PICKED
  ↓ (user clicks Submit OR presses S)
SUBMITTED → write to JSONL, advance scenario
```

**Interactions**:
- Click on illegal vertex/edge: red flash, no state change. The mask is recomputed via the standalone module — no UI-side legality logic.
- Undo (U): revert from `SETTLEMENT_PICKED` to `SHOW_SETTLEMENT_PICK`, or from `ROAD_PICKED` to `SHOW_ROAD_PICK`. Cannot undo a submitted scenario (use Skip on the next one if it was a mistake).
- Submit (S): only enabled in `ROAD_PICKED`. Calls `session.submit(...)`.
- Skip (K): always enabled. Calls `session.skip()`.
- Quit (Q): always enabled. Calls `session.quit()` and exits.

**Quality flag**: if `decision_time_ms < 15000` (15 seconds), the row carries `quality_flag = "fast"` in the JSONL. Spot-checking these rows later catches labeling fatigue. Not a rejection — the user might legitimately recognize a position quickly.

**Existing gui/ reuse**: import `src/catan_rl/gui/board_renderer.py:draw_board` for the hex tile + vertex + edge rendering. Wrap with the labeling-specific overlay (legal/illegal highlight, prior-pick coloring). The renderer's vertex/edge pixel-centroid tables are the same ones the click handler maps against — single source of truth for coordinates.

---

## D. Persistence layer (`src/catan_rl/labeling/store.py`)

**Surface**:

```python
def append_scenario(scenario: dict, path: Path) -> None:
    """Atomic append. Write to temp file, fsync, os.replace."""

def load_scenarios(path: Path) -> list[dict]:
    """Read all rows. Migrate older schema_versions to current."""

def count_scenarios(path: Path) -> int:
    """Fast row count for progress display; does not parse JSON."""

def repair_jsonl(path: Path) -> int:
    """Detect + remove malformed trailing line (crash recovery).
    Returns number of bytes truncated."""
```

**Atomicity** (`append_scenario`):
1. Read existing file size (`os.stat(path).st_size`).
2. Open in append mode (`"ab"`).
3. Serialize the scenario dict to a single line ending in `\n`.
4. `write(...)` + `flush()` + `os.fsync(...)`.
5. Close.

Using append mode + a single `write()` for a < 1 KB row is atomic on POSIX (`write(2)` to an `O_APPEND` fd is atomic for writes ≤ PIPE_BUF, and ext4/HFS+/APFS honor this for small writes). Tested under simulated SIGKILL in `tests/unit/labeling/test_store.py::test_atomic_append_under_sigkill`. For paranoia, `repair_jsonl(...)` is called on every session start: if the last line doesn't parse as JSON, it's truncated.

**Schema migration**: `load_scenarios` reads `schema_version` per row. **v3 is the current target** (`SCHEMA_VERSION = 3`, spec `setup-scorer-and-blind-reveal` D0+D3): on top of v2's `source` / `ruleset` it adds `replay_of` and the five `SCORER_ROW_FIELDS`, all defaulted to `None` by `_migrate_row`. (v2, spec `setup-labeling-and-champion-finetune` D3, added the two OPTIONAL provenance fields `source` (`"tool"` | `"game"`) and `ruleset` (`"R0"`).) `_REQUIRED_FIELDS` is unchanged, so every v1 row keeps loading. **The on-disk file is never rewritten by the migration** — JSONL stays in its as-written state forever, migrations happen in memory at read time. This is non-negotiable: the raw labels are the durable artefact.

**Second writer (D3)**: `catan_rl/labeling/from_record.py` exports the owner's two setup decisions out of a `scripts/play_vs_model.py` replay into this same store with `source="game"`, so playtesting grows the corpus as a side effect. It REFUSES a record that is not `metadata.setup_observed`, is `partial`, has no `human` seat, or is not `metadata.human_authored` — a reconstructed placement is not a label, and neither is one a bot made.

That last refusal is the load-bearing one. `play_vs_model.py` stamps `PlayerSpec(kind="human")` on the non-bot seat UNCONDITIONALLY, but under `--self-test` (`env._auto_human`) the base env AUTO-PLAYS that seat with its built-in heuristic, opening included — a record that is structurally indistinguishable from a played game. Without the attestation the adapter would convert heuristic openings into owner labels, violating the directive that heuristic openings must not influence policy openings. `human_authored` is written by the recorder off the live env flag, serialised by `replay/io.py`, and an ABSENT key reads as `False` (never attested). CLI: `scripts/export_game_labels.py`; a file that fails to LOAD is reported as a skip with its reason rather than aborting the directory scan.

---

## E. JSONL → NPZ converter (`scripts/convert_labels_to_bc_shard.py`)

**Surface**:

```bash
python scripts/convert_labels_to_bc_shard.py \
  --labels data/labels/setup/v1/scenarios.jsonl \
  --out data/bc/human_openings/v1 \
  --held-out-frac 0.2          # default (library and CLI); 0 disables the split
```

**AS BUILT** (spec `setup-labeling-and-champion-finetune` D4). Logic lives in
`src/catan_rl/labeling/to_shard.py`; the script is a thin CLI per repo
convention. Four corrections to the behaviour described below:

* **the held-out split is decided HERE, not at gate time.** With
  `--held-out-frac > 0` the labels are split by `game_seed`
  (`labeling/store.py::held_out_split`) and only the TRAIN half is written into
  the shard; the withheld `game_seed`s are stamped into the manifest as
  `held_out_game_seeds`, and `scripts/eval_setup_agreement.py` reads them from
  there. `bc/finetune.py` reads the same manifest field and excludes those
  seeds from the anchor rollouts too, so a held-out opening reaches the
  candidate through NO path. If the split were re-derived at eval time over the
  same JSONL — as an earlier revision of this slice did — Gate 1 would score the
  candidate on rows it was fine-tuned on, i.e. report memorisation as
  generalisation in the one gate whose stated remedy for a marginal result is
  MORE LABELS. `--held-out-frac 0` produces a shard with no held-out set, which
  BOTH `bc/finetune.py::finetune` (unless `allow_ungated=True`) and the gate CLI
  REFUSE rather than inventing one. `to_shard.convert`'s own default is **0.2**,
  matching the CLI — it used to be 0.0, so any caller that did not repeat the
  flag built an ungateable shard. Fail-closed consequence: `held_out_split`
  always withholds at least one seed, so a SINGLE-seed corpus now raises
  `LabelConversionError` under the default (pass `held_out_frac=0.0` explicitly
  to convert such a corpus whole);

* the obs dict is **12 keys, not 10** — the ten float members plus
  `opponent_kind` / `opponent_policy_id` (`bc/loader.py`), which the plan
  predates;
* every human row is **duplicated across each opponent kind** the gates and the
  successor self-play use (`DEFAULT_OPPONENT_KINDS`), because the policy
  conditions on an opponent-id embedding and a single-kind stamp would leave the
  openings unexpressed under the others. Duplicates share a `game_id` so
  `train_val_split` cannot straddle a scenario;
* the **road row's obs is built on the POST-settlement state** (the plan was
  silent). The road head's legal set is defined by the settlement just placed,
  so a pre-settlement obs would train the policy to pick a road from a position
  it never occupies — and the labeled edge would not even be legal there.

A human corpus is hundreds of scenarios, so ONE shard is written rather than the
streaming multi-shard layout `bc.dataset` needs for millions of heuristic rows;
`--shard-size` is therefore not a flag.

**Behavior**:
1. Read every JSONL row via `store.load_scenarios`.
2. For each row:
   - Reconstruct `catanGame(seed=row["game_seed"])`.
   - Replay `row["prior_picks"]` through the engine (snake-draft order).
   - At the user's decision point, run the current `ObsEncoder.build_obs(...)` on the reconstructed state → **12-key** obs dict (see AS BUILT above).
   - Build the 12-key mask dict via `compute_action_masks(...)` (must match what the UI showed at label time). **AS BUILT**: `to_shard._obs_and_mask` calls `compute_action_masks` on the replayed state itself, so there is no separate stored mask to round-trip against and no `test_mask_roundtrip`; what the tests pin instead is that a labeled pick is LEGAL under that mask (`tests/unit/labeling/test_to_shard.py::test_an_illegal_label_is_refused_not_dropped`, `::test_the_road_row_sees_the_board_after_its_own_settlement`).
   - Build the 6-head action tensor: `[type=BuildSettlement, corner=row["settlement_vertex"], edge=irrelevant, tile=irrelevant, res1=irrelevant, res2=irrelevant]` for the settlement step; a *separate* row for the road step: `[type=BuildRoad, corner=irrelevant, edge=row["road_edge"], ...]`. **Two NPZ rows per JSONL scenario** — the BC loss is relevance-weighted so this is the natural shape.
   - Set `belief_target` to the env's GT at the decision state (typically uniform-zero at setup phase since no dev cards drawn yet — the obs encoder handles this).
   - Set `z_disc = 0.0` (no game-outcome label; the value-loss weight zeros out per §F.2).
3. Pack rows into NPZ shards of `--shard-size` rows each (default 5000 — smaller than the BC pipeline's 5000-games-per-shard since human labels are precious).
4. Write `manifest.json` matching `bc/dataset.py:generate_dataset`'s output format so `BcDataset(data_dir=...)` loads it identically. This includes the `forced_rule_version` / `ruleset_version` stamps (`policy/obs_schema.FORCED_RULE_VERSION` / `RULESET_VERSION`) — `bc.loader.load_manifest` raises `StaleCorpusError` on an unstamped or stale manifest, so a converter that omits them produces an unloadable corpus.

**Key invariant**: the obs emitted by the converter MUST equal what `obs_encoder.py` emits on the reconstructed state at the moment of decision. This is the load-bearing claim of the entire pipeline — if it fails, the BC fine-tune trains on out-of-distribution obs. Pinned by `tests/unit/labeling/test_to_shard.py::test_row_obs_equals_the_encoder_on_the_replayed_state` (the planned `tests/integration/test_labels_to_npz_pipeline.py` was not built — see §8.6).

**Determinism**: every ARRAY the converter emits must be bit-identical across
runs given the same JSONL. Byte-identical *files* are explicitly NOT claimed —
`np.savez_compressed` stamps each ZIP member with the local time. Pinned by
`tests/unit/labeling/test_to_shard.py::test_conversion_is_deterministic`; the
load-bearing obs pin is
`::test_row_obs_equals_the_encoder_on_the_replayed_state`.

---

## F. BC fine-tune integration (`src/catan_rl/bc/finetune.py`)

> **SUPERSEDED — read this box before F.1-F.4.** The lean opening program
> (adopted 2026-08-10) and spec `setup-labeling-and-champion-finetune` D5
> replace this section's premise. The owner's labels are the **SOLE** opening
> teacher; there is NO heuristic-corpus mixing and NO corpus regeneration, so
> F.1's `WeightedConcatDataset` and its 50x weight do not exist. The fine-tune
> target is the **champion directly** (`runs/anchors/ptr_v1_u500.pt`), not
> `checkpoints/bc/best.pt`.
>
> Anti-forgetting is instead an **online self-distillation KL** against a frozen
> copy of the champion, evaluated on freshly sampled NON-setup states drawn from
> games whose setups are FORCED to labeled openings
> (`catan_rl/bc/anchor_states.py`). Anchoring on ordinary self-play states would
> constrain the distribution the fine-tune LEAVES rather than the one it moves
> toward. Simplifying the anchor to hard-label self-BC is a spec violation.
>
> Two properties of the anchor states are load-bearing and easy to lose. (i) The
> games are **cycled across every `opponent_kind` the shard moves**
> (`ANCHOR_OPPONENT_KINDS == to_shard.DEFAULT_OPPONENT_KINDS`; only the obs stamp
> varies, the seat is always driven by the heuristic) — the fine-tune's gradient
> reaches all three id-conditional slices, so an anchor read only under
> `HEURISTIC` would leave drift in the two slices the successor self-play runs
> under unmeasured and unpenalised. (ii) The openings withheld for Gate 1 are
> **excluded** (`sample_anchor_states(..., exclude_game_seeds=...)`, fed from the
> shard manifest), because a held-out opening that shapes the candidate through
> the KL term is not held out.
>
> (iii) The plies after the forced opening are walked by the **FROZEN CHAMPION
> ITSELF** (`sample_anchor_states(..., policy=...)`, a REQUIRED argument), so the
> anchor covers the champion's on-policy midgame downstream of the owner's
> openings — not merely "reachable from" them. The walker SAMPLES, matching the
> deployed rollout/eval paths (`eval.harness._play_one_game`), and is the frozen
> copy rather than the trainable one, so the anchor's state distribution is not a
> moving target that drifts with the update it bounds. `held_out_anchor_drift`
> inherits the same walker (it walks with the BASE champion). The argument has no
> default on purpose: a defaulted walker is how the forbidden random fallback
> would come back silently.
>
> The anchor also carries a **frozen-VALUE guard**: `anchor_terms` returns
> `KL` and `MSE(V_ft, V_frozen)` from one pair of forward passes, and the
> objective is `L_BC + kl_coef*KL + anchor_value_coef*MSE_value`
> (`anchor_value_coef` default **10.0**, set by measurement — see the field
> docstring). The six action heads are not the whole champion: the deployed
> search reads the value head through `sigma(3.22V - 1.14)`, so unconstrained
> value drift is a deployment-visible regression the KL term structurally cannot
> see.
>
> `anchor_terms` also reports **per-head coverage** — the denominators the
> relevance-normalised KL was divided by, carried on `AnchorTerms`, `AnchorDrift`
> and every `history.json` step. Without it the scalar is unreadable: a small KL
> can mean the heads held OR that the sampled states never exercised them. Heads
> whose own mask is entirely False are excluded from those denominators
> (`PLAY_KNIGHT`'s `tile` mask is all-False at every node offering it, since
> `env/masks.py` writes `tile_mask` only in the robber-placement branch), because
> their KL is identically zero and counting them understates measured drift.
> MEASURED consequence, worth knowing before reading a drift number: on a walk
> from a randomly-initialised stand-in the **corner head is reached on ~0.5% of
> anchor states even at 256**, so the anchor bound says little about settlement
> placement at the default `n_anchor_states`.
>
> `finetune()` REFUSES a shard whose manifest withheld no `game_seed`
> (`UngatedShardError`) unless `FinetuneConfig.allow_ungated=True`. The gate CLI
> refuses such a shard too — but only after the run, when the labels are already
> spent on a candidate no held-out measurement can read.
>
> F.2 survives in substance: the value loss is zeroed **per row** on human rows,
> via the new optional `value_row_mask` on `bc.loss.bc_loss` (default `None` =
> the previous behaviour, bit-identically).
>
> Epoch (D6): `ptr_v1_u500.pt` carries no ruleset stamp, so the lineage is
> **R0**; the candidate is stamped R0 explicitly. Deliverables (D8): the label
> corpus, the candidate checkpoint, and a frozen copy designated the
> **human-opening prior** — which the successor self-play slice MUST be able to
> KL-anchor to at setup nodes, or the installed openings are expected to decay
> on contact with PPO.

**Surface (as planned; superseded above)**:

```python
def finetune(
    base_checkpoint: Path,                    # path to checkpoints/bc/best.pt
    heuristic_dataset_dir: Path,              # data/bc/v1/
    human_dataset_dir: Path,                  # data/bc/human_setup_finetune/
    human_weight: float = 50.0,               # WeightedConcatDataset weight
    n_steps: int = 5000,
    val_split: float = 0.20,
    output_dir: Path = Path("runs/bc/v1_human_finetune"),
    seed: int = 0,
) -> Path:
    """Returns path to best.pt."""
```

### F.1 Dataset mixing

`WeightedConcatDataset(datasets=[heuristic_ds, human_ds], weights=[1.0, 50.0])`. The 50× weight is calibrated to roughly match per-batch sample frequency between the two datasets: with ~30k heuristic games × ~50 (s,a) per game = 1.5M heuristic samples and ~500 human-setup samples, a 50× weight on the human side makes them appear ~1/60 of batches instead of ~1/3000. Configurable in `configs/bc_human_finetune.yaml`.

**Test**: `tests/unit/bc/test_finetune_dataset.py::test_human_sample_frequency` — given mock datasets of size 1500 and 500 with weights 1.0 and 50.0, draw 10k batches of size 1024, assert human-sample fraction is within ±5% of the analytic prediction `(500*50) / (1500*1 + 500*50) ≈ 94.3%` (high — the weight is intentionally strong; the heuristic is the majority opener but human labels are the focus).

### F.2 Loss

Same as `bc/loss.py` — relevance-weighted CE per head, value MSE @ 0.1, belief soft-CE @ 0.05. **For human-label rows**, the value-loss weight is multiplied by 0 (the `z_disc` field is 0 by construction because we don't have a game outcome). This zero-multiplier is implemented via a per-row `value_loss_mask` boolean in the batch dict; the loss is `mse * value_loss_mask.float()`. No special-casing in the loss code path; the mask handles it.

**Test**: **AS BUILT** the mask is the optional `value_row_mask` argument on `bc.loss.bc_loss` (not a batch-dict key), pinned by `tests/unit/bc/test_loss.py::test_value_row_mask_default_is_bit_identical_to_the_old_behaviour` and `::test_value_row_mask_zeroes_the_value_term_for_masked_rows`. The mean is renormalised over the CONTRIBUTING rows (so mixing human rows in cannot shrink the value signal the real rows carry), with a `clamp_min(1.0)` on the denominator so an ALL-masked batch — which is exactly what the human-only fine-tune sends — yields a finite zero rather than NaN. The planned `test_finetune_loss.py` mixed-batch assertion does not exist because §F.1's heuristic/human mixing does not; `tests/unit/bc/test_finetune.py::test_value_loss_is_zero_on_human_rows` pins the same property end-to-end.

### F.3 Optimizer + schedule

| Param | Value | Rationale |
|---|---|---|
| Optimizer | AdamW (β=(0.9, 0.999), eps=1e-5, weight_decay=1e-4) | Match Step 3 BC |
| Peak LR | **5e-5** (lower than Step 3's 3e-4) | Fine-tune — don't blow away the BC anchor |
| LR schedule | Constant after 200-step warmup | Match Step 3 spirit; shorter warmup since the model is already trained |
| Batch size | 1024 | Match Step 3 |
| Max steps | 5000 | Roughly 5 epochs over the human + heuristic mix at default weights |
| Early stop | Held-out NLL on **human-only val split**, patience 3 evals (every 200 steps) | The whole point is human-setup agreement; gate the early-stop on that |
| Grad clip | max_norm=1.0 | Standard |

### F.4 Validation

**AS BUILT**: 20% of the human labels are held out **by `game_seed`, at CONVERSION time** (`--held-out-frac`, above), not stratified by `draft_position` and not re-derived at eval time. Splitting by seed is what stops a draft's position-4 label landing in the held-out set while the position-1 label it is conditioned on was trained on; splitting in the converter is what makes "held out" a property of the CHECKPOINT rather than of one code path. `bc/finetune.py` trains on the resulting shard and — reading `held_out_game_seeds` back from its manifest — keeps the same seeds out of the anchor rollouts.

The per-step logging below is the source plan's design and is **not built**: `finetune()` writes a `history.json` (per-step `total` / `policy` / `value` / `anchor_kl` / `anchor_value_mse` / `anchor_head_relevance`, plus run-level `candidate` / `human_opening_prior` / `n_rows` / `ruleset` / `held_out_game_seeds` / `held_out_gated` / `allow_ungated`), and agreement is measured once, after the fact, by `scripts/eval_setup_agreement.py`.


- `finetune/val_nll_human_only` — NLL on the human-only val split.
- `finetune/val_top1_settlement` — top-1 corner-head match for setup-phase rows. **This is the load-bearing metric** for §6 Gate 1.
- `finetune/val_top1_road` — top-1 edge-head match.
- `finetune/val_nll_heuristic_only` — NLL on a heuristic-only val sample (canary: the model should not regress on heuristic gameplay).

---

## 7. File layout (new code)

```
src/catan_rl/labeling/             (new package; allowed to import gui/)
├── __init__.py
├── scenario_gen.py                Per §A. Generator yielding scenarios from a board+seed.
├── session.py                     Per §B. Session manager + manifest + resume.
├── store.py                       Per §D. JSONL persistence + atomic append + repair + `held_out_split` (the ONE definition of the split, shared by converter and gate).
├── ui.py                          Per §C. Pygame UI layer.
├── from_record.py                 D3. play_vs_model record → label rows (source="game").
└── to_shard.py                    D4 (§E logic). Label store → BC shard; imports no gui/.

src/catan_rl/bc/
├── finetune.py                    D5. Champion fine-tune + online self-distillation anchor — `anchor_terms` returns KL **and** frozen-value MSE; REFUSES an ungated shard (`UngatedShardError`) unless `allow_ungated=True`.
├── anchor_states.py               D5. Non-setup anchor states from FORCED labeled openings, walked forward by the FROZEN CHAMPION (`policy=` is REQUIRED — no default walker).
├── loss.py                        D5. `bc_loss(..., value_row_mask=...)` (optional, default None).
└── gates.py                       D7. `setup_agreement_gate` + `paired_wr_non_inferiority`.

scripts/
├── label_setup.py                 CLI entry: `python scripts/label_setup.py [--session-size 20]`.
├── convert_labels_to_bc_shard.py  Per §E / D4. Thin CLI over `labeling/to_shard.py`.
├── export_game_labels.py          D3. Thin CLI over `labeling/from_record.py`.
├── eval_setup_agreement.py        D7 gate 1: held-out top-1 agreement, candidate vs baseline. Takes `--shard-dir` and reads the held-out seeds out of its manifest; refuses a shard that withheld nothing.
└── eval_wr_non_inferiority.py     D7 gate 2: two identically-seeded `EvalHarness` rounds (candidate, baseline) vs the heuristic, fed to `paired_wr_non_inferiority`. Refuses unless BOTH checkpoints are stamped R0.

configs/                           **NEITHER FILE EXISTS — neither was built.**
├── labeling.yaml                  Planned defaults (data dir, session size,
│                                  time-flag threshold). The labeling defaults live in code
│                                  and §B's per-session cap was dropped (sessions are
│                                  unlimited), so the file has no remaining content.
└── bc_human_finetune.yaml         Planned fine-tune config. AS BUILT the fine-tune is
                                   configured by the `bc/finetune.py::FinetuneConfig`
                                   dataclass, passed explicitly by the caller — a one-shot
                                   champion fine-tune is a decision, never a side effect of
                                   a default config file.

tests/
├── unit/labeling/
│   ├── test_scenario_gen.py       Per §8.1.
│   ├── test_session.py            Per §8.2.
│   ├── test_store.py              Per §8.3.
│   ├── test_ui.py                 Per §8.4 (SDL_VIDEODRIVER=dummy).
│   ├── test_from_record.py        D3 adapter + store v2 (AS BUILT).
│   └── test_to_shard.py           D4 converter incl. the load-bearing obs pin (AS BUILT).
├── unit/bc/
│   ├── test_finetune.py           D5: smoke, R0 stamp, value-zero, anchor bound (AS BUILT).
│   ├── test_loss.py               D5 `value_row_mask` (AS BUILT; F.1 mixing does not exist).
│   └── test_gates.py              D7 gate arithmetic (AS BUILT).
└── integration/
    └── test_labeling_smoke.py     End-to-end with mocked user input.

data/labels/setup/v1/scenarios.jsonl       (created at runtime)
data/labels/setup/v1/sessions/<uuid>/      (created per session)
data/bc/human_openings/v1/                 (generated by converter)
runs/finetune/human_openings/              (candidate.pt + human_opening_prior.pt + history.json)
```

---

## 8. Testing (TDD discipline, tests-first per Step 3 + Step 4 convention)

Tests are written **before** implementation, per the user's established preference. The patterns below target the failure modes that bit `bc/dataset.py` (silent action filtering) and the historical hex-board UI bugs.

### 8.1 `tests/unit/labeling/test_scenario_gen.py` (~10 tests)

- `test_determinism_per_seed`: byte-identity across two runs with the same seed (the §0.1 preflight, also pinned as a unit test).
- `test_pick1_has_empty_prior_picks`: draft_position == 1 implies `prior_picks == []`.
- `test_pick2_has_one_prior_pick`: draft_position == 2 implies `len(prior_picks) == 1` with the P1 settle+road.
- `test_pick3_has_two_prior_picks`: P1's pick + P2's first pick.
- `test_pick4_has_three_prior_picks`: full chain.
- `test_legal_mask_nonempty`: every yielded scenario has at least one legal corner.
- `test_legal_mask_matches_compute_action_masks`: exact equality vs `compute_action_masks(...)`.
- `test_acting_player_matches_snake_draft`: at positions 1+4 acting_player==1, at 2+3 acting_player==2.
- `test_prior_picks_replayable`: applying prior_picks to a fresh engine reproduces the yielded board_state.
- `test_scenario_id_unique`: 1000 scenarios have 1000 distinct UUIDs.

### 8.2 `tests/unit/labeling/test_session.py` (~6 tests)

- `test_manifest_fields_present`: session_id, start_time, labeler_id, scenarios_completed.
- `test_submit_appends_jsonl`: after `submit(...)`, scenarios.jsonl has +1 row.
- `test_resume_restores_scenario_index`: simulate quit-mid-scenario, resume, verify the same scenario is shown.
- `test_skip_does_not_append`: `skip()` advances scenarios_completed but does not write to JSONL.
- `test_quit_finalizes_manifest`: manifest gets end_time populated.
- `test_concurrent_append_does_not_corrupt`: two sessions writing concurrently to the same JSONL (pathological — single-user app, but worth pinning). Use file-locking via `fcntl.flock` if needed.

### 8.3 `tests/unit/labeling/test_store.py` (~5 tests)

- `test_round_trip`: write a scenario, read it back, assert byte-equality after `json.loads`.
- `test_schema_version_field_present`: every written row has `schema_version` populated.
- `test_atomic_append_under_sigkill`: spawn a subprocess that writes 100 rows, SIGKILL it mid-write, parent reads back: every line that exists is valid JSON.
- `test_repair_jsonl_truncates_malformed_trailing_line`: pre-corrupt last line, `repair_jsonl` removes it, file remains parseable.
- `test_count_scenarios_no_full_parse`: 10k rows; `count_scenarios` returns in < 100 ms (use `wc -l`-equivalent).

### 8.4 `tests/unit/labeling/test_ui.py` (~4 tests, headless via `SDL_VIDEODRIVER=dummy`)

- `test_click_on_legal_vertex_registers`: simulate click on a known legal centroid, assert UI transitions to `SETTLEMENT_PICKED` state.
- `test_click_on_illegal_vertex_rejected`: simulate click on a non-legal vertex centroid, assert state unchanged + visual flash flag set.
- `test_undo_reverts_to_show_settlement_pick`: from `ROAD_PICKED`, press U, assert state == `SHOW_SETTLEMENT_PICK` (note: full undo from `ROAD_PICKED` goes back two states — verified explicitly).
- `test_submit_appends_scenario`: simulate full pick + submit, verify `session.submit(...)` was called with the expected args.

### 8.5 `tests/integration/test_labeling_smoke.py`

End-to-end: spawn a `LabelingSession`, mock `pygame.event.get` to emit a hardcoded sequence of 5 (vertex_click, edge_click, submit) tuples. After the sequence, assert `scenarios.jsonl` has 5 well-formed rows matching the expected (vertex, edge) per scenario.

### 8.6 `tests/integration/test_labels_to_npz_pipeline.py`

> **NOT BUILT — the coverage landed as `tests/unit/labeling/test_to_shard.py`.** The
> converter reconstructs the engine state itself and calls the real encoder, so the
> planned integration seam has no extra state to cross and the pins run as unit tests:
> `::test_row_obs_equals_the_encoder_on_the_replayed_state` (the load-bearing one),
> `::test_two_rows_per_scenario_settlement_then_road`,
> `::test_conversion_is_deterministic` (arrays, not bytes — see §E),
> `::test_shard_loads_through_bcdataset_with_no_stale_corpus_error`, plus the
> held-out-split pins §E AS BUILT describes. `test_mask_roundtrip` has no AS BUILT
> counterpart (§E explains why).

- `test_per_row_obs_equals_encoder_output`: write 10 JSONL rows, run converter, load via `BcDataset`, for each row assert `dataset[i]["obs"]` equals `obs_encoder.compute_obs(reconstructed_state)`. **The load-bearing test of the entire pipeline.**
- `test_mask_roundtrip`: same setup, assert `dataset[i]["mask"]` equals `compute_action_masks(reconstructed_state)`.
- `test_converter_determinism`: run converter twice on the same JSONL, assert NPZ shards are byte-identical.
- `test_two_rows_per_scenario`: 5 JSONL rows produce 10 NPZ rows (one settle + one road per scenario).

### 8.7 `tests/integration/test_bc_finetune_smoke.py`

> **NOT BUILT — superseded, and the coverage landed as `tests/unit/bc/test_finetune.py`.**
> The heuristic-canary assertions below presuppose the §F.1 heuristic/human MIXING that
> the §F SUPERSEDED box removes: there is no `val_nll_heuristic_only` because there are no
> heuristic rows. Anti-forgetting is asserted instead as a bound on the self-distillation
> anchor (`::test_the_anchor_term_bounds_non_setup_drift`), alongside
> `::test_smoke_finetune_runs_end_to_end`, `::test_the_candidate_is_stamped_r0`,
> `::test_value_loss_is_zero_on_human_rows`, and the anchor-scope pins
> (`::test_anchor_states_are_never_setup_states`,
> `::test_anchor_states_span_every_opponent_kind_the_shard_moves`,
> `::test_held_out_openings_never_reach_the_anchor_rollouts`).

- Load a tiny BC checkpoint (`tests/fixtures/bc_tiny.pt` — 4-layer scaled-down policy, ~10k params).
- Generate 50 mock human-label samples + 100 mock heuristic samples.
- Fine-tune for 100 steps.
- Assert: (a) `val_nll_human_only` decreases by ≥ 20% over the 100 steps, (b) the heuristic-canary `val_nll_heuristic_only` does not increase by > 10% (no catastrophic forgetting), (c) wall-clock ≤ 2 min on M1 Pro CPU (perf canary, same convention as Step-4 §5 preamble).

### 8.8 Test-budget commentary

Targets the patterns that bit `bc/dataset.py` and the hex-board UI risk class:
- **Silent action-filtering after state transition**: `test_to_shard.py::test_row_obs_equals_the_encoder_on_the_replayed_state` — if the converter caches stale env_state, this fails. (`::test_the_road_row_sees_the_board_after_its_own_settlement` is the same risk on the road step, where a stale pre-settlement state would make the labeled edge illegal.)
- **Click coordinate mismatch**: §0.2 preflight + `test_ui.py::test_click_on_legal_vertex_registers` (the 126-centroid fixture is the durable form).
- **JSONL corruption on crash**: `test_store.py::test_atomic_append_under_sigkill` + `test_repair_jsonl_truncates_malformed_trailing_line`.
- **Schema drift across labeling and training**: schema_version field + read-time migration; pinned by `test_store.py::test_schema_version_field_present`.

---

## 9. Acceptance gate

> **SUPERSEDED for the human-opening fine-tune** by spec
> `setup-labeling-and-champion-finetune` D7, implemented in `bc/gates.py`:
>
> * **Gate 1** keeps its shape but the bar is the CALIBRATED
>   `max(0.30, pre_finetune_baseline + 0.10)` — the clause below that the later
>   plan revision had dropped — and the result is reported WITH a binomial CI
>   (`setup_agreement_gate`). The CI is information, not a second gate: at the
>   ~40 held-out scenarios a 200-scenario corpus affords the estimate carries
>   roughly +-14pp, so a marginal result's remedy is MORE LABELS.
> * **Gates 2 and 3 are replaced by ONE test**: a CI-based non-inferiority check
>   on paired-seed full-game WR, PASS iff the lower bound on
>   `WR_ft - WR_pre` exceeds `-0.05` (`paired_wr_non_inferiority`). Gate 3 as
>   written failed a perfectly neutral candidate about half the time (paired SE
>   ~2pp at n=600), which made the -5pp Gate 2 beneath it vacuous. There is no
>   midgame-position eval in this repo; full-game WR is the metric.
> * **Gate 1's held-out set is the converter's**, read from the shard manifest's
>   `held_out_game_seeds` (see §E AS BUILT). The gate CLI refuses a shard that
>   withheld nothing rather than re-deriving a split of its own.
> * **Gate 1 is measured under `opponent_kind = HEURISTIC`**, stamped explicitly
>   by `finetune.setup_agreement`. `to_shard.rows_for_label` returns
>   PRE-duplication rows whose `opponent_kind` is the encoder default
>   `OPP_KIND_UNKNOWN` — the one kind `DEFAULT_OPPONENT_KINDS` deliberately
>   excludes from the shard — so reading the gate there would measure the single
>   opponent-id conditional slice the fine-tune never trains, and D4's own
>   reasoning says that slice need not agree. `HEURISTIC` is both in the shard
>   and the kind Gate 2's full-game eval plays.
> * **Gate 2 is run by `scripts/eval_wr_non_inferiority.py`.** It builds two
>   identically-configured `EvalHarness` rounds (`opponent_types=("heuristic",)`,
>   one shared `--seed`), whose seed plans derive from `self.seed` + the opponent
>   label alone and are therefore paired by construction; a plan that ever
>   stopped matching raises `UnpairableEvalError` rather than reporting an
>   unpaired number. It refuses unless BOTH checkpoints read back R0 from
>   `checkpoint_ruleset` — fail closed, never annotate.
> * Both gates run **R0** and only once **>=200 labeled scenarios exist**. As of
>   this slice neither has been RUN — only the code landed.

Compound gate. **The fine-tuned BC checkpoint is promoted to the Step-4 anchor warm-start iff all three sub-gates pass.** Until promotion, the existing pure-heuristic BC checkpoint remains the Step-4 anchor.

### Gate 1 — Setup-agreement with human labels (≥ 30% top-1)

On the 20% held-out validation split of `data/labels/setup/v1/scenarios.jsonl`, the fine-tuned BC's `corner_settlement` head must achieve ≥ **30%** top-1 match against the user's chosen settlement vertex at the held-out scenarios.

Calibration: the pre-fine-tune BC (heuristic-only) is expected to score ~5-15% on this metric (the heuristic and the user share some priors but not many). 30% is **substantially higher** than the pre-fine-tune baseline AND ≥ 6× chance (chance = 1/avg_legal_count ≈ 1/30 ≈ 3.3%). Both halves matter: clearing chance + clearing the heuristic baseline = "the fine-tune is learning something specifically from the human data."

**If the pre-fine-tune baseline measures > 25%**, the 30% gate is too lax; revise upward to `baseline + 0.10` at the next plan revision. This is recorded as a measurement-driven adjustment, not a guess; see §6 of `v2_step3_bc.md` for the same pattern applied to NLL gates.

### Gate 2 — Heuristic WR not regressed by > 5pp

Symmetrised WR vs the heuristic over 200 games per seat × N=3 seeds. **Pass**: WR ≥ `WR_BC_pre_finetune - 0.05`. The fine-tune touches the setup heads but the model is shared with gameplay heads via the encoder; we verify no catastrophic forgetting of gameplay competence.

If WR regresses by > 5pp: **diagnosis**: (a) `human_weight=50.0` over-amplified the human signal; lower to 10-20× and retry. (b) The fine-tune ran too long; reduce `n_steps`. (c) The pre-existing BC anchor was already fragile; this is a Step-3 issue surfaced by the fine-tune and goes back to Step 3.

### Gate 3 — WR vs heuristic ≥ pre-fine-tune BC's WR

Symmetrised. Same 200×3 setup as Gate 2. **Pass**: `WR_BC_finetuned ≥ WR_BC_pre_finetune` (no minimum margin — equivalence is acceptable since the fine-tune's primary metric is Gate 1).

This is a **floor**, not a ceiling. The fine-tune doesn't need to win more games — it needs to play better setups. Subsequent PPO will exploit the better setups.

### Diagnosis ladder when a gate fails

- **Gate 1 fails (< 30% top-1)**: either the human dataset is too small (< 200 scenarios — minimum-yield gate fails), the `human_weight` is too low (raise from 50 → 100 and retry), OR the user's labels are inconsistent (audit via §STOP/RESUME spot-check at 100 scenarios).
- **Gate 2 fails (heuristic WR regressed > 5pp)**: as above (over-amplified human signal or over-trained).
- **Gate 3 fails (WR collapsed)**: the fine-tune broke gameplay heads via shared-encoder updates. Switch to a **head-only fine-tune** (freeze the encoder, train only the `corner_settlement` + `edge` heads) for the next pass.

---

## 10. Compute budget

**Labeling**: user-paced; throughput is determined by the labeler, not the plan. Earlier 1.5 min/scenario estimate was conservative — the labeler has indicated faster pace is achievable. Distribute across however many sessions the user finds comfortable; STOP/RESUME gates at 50, 100, 200, 500 scenarios drive when the next decision happens, not session count. For reference: at 30 sec/scenario, 200 scenarios = ~1.7 hours; 500 scenarios = ~4.2 hours.

**Engineering**: ≤ **5 days** hard cap (per §11 risk register: UI complexity creep is the biggest engineering risk).

| Phase | Days |
|---|---|
| Scaffolding (scenario_gen, store, session, configs) | 1 |
| Pygame UI (renderer adapter + click handler + state machine) | 2 |
| Converter (JSONL → NPZ) | 0.5 |
| BC fine-tune integration | 1 |
| Tests (unit + integration; tests-first) | 0.5 (interleaved) |

**BC fine-tune compute**: 5000 steps × 1024 batch × ~80 ms/step = ~7 minutes on M1 Pro CPU. Trivial compared to Step 3 or Step 4. Per-seed cost is negligible; run N=3 seeds for the §9 acceptance gate.

**Eval (Gate 2 + Gate 3)**: 200 games × 3 seeds × 2 seats × ~3 sec/game = ~1 hour. Run after each fine-tune.

---

## 11. Risk register

| Risk | Likelihood | Severity | Mitigation |
|---|---|---|---|
| Opponent prior-pick quality (if heuristic chosen) | **N/A — §2 picks user-labels-both-sides** | High | User-labels-both-sides is the chosen path; no heuristic opponent in labeled data. |
| UI complexity creep | Medium | Medium | Hard 5-day engineering cap. **AS BUILT** the only per-scenario inputs are the settlement and road clicks — the archetype control was removed rather than simplified. No multi-session, no auth, single-user. |
| Schema drift between labeling and BC training | High | Medium | Store `game_seed` + `prior_picks` so the obs is **regenerable** via the converter at any future obs-schema version. JSONL on-disk never rewritten by migrations. |
| User commitment threshold | High | High | §STOP/RESUME minimum-yield gate (200 scenarios) before BC fine-tune; below that, validation-only use. The data is durable regardless of final use. |
| Labeling fatigue → late-session data quality drops | Medium | Medium | Sessions are user-paced (no auto-cap); UI shows session timer + scenario count so the user can self-monitor. `quality_flag = "fast"` for sub-15-second decisions surfaces individual rows for spot-check audit. If fatigue is observed in spot-checks, the user can adopt their own per-session cadence; the plan does not enforce one. |
| Click-handler legal-mask drift from env masks | Low | High | Single source of truth: UI calls `compute_action_masks` at click time; cannot diverge. §0.2 preflight pins all 126 centroids. |
| JSONL append corruption on crash | Low | Medium | Atomic POSIX append for sub-PIPE_BUF rows + `repair_jsonl` on every session start. `test_store.py::test_atomic_append_under_sigkill` pinning. |
| User loses interest, abandons after 50 scenarios | High | Medium | Plan acceptable degraded use (validation-only at 50-100 scenarios); 200 is the full-integration gate. Labels durable regardless. |
| Per-scenario throughput slower than user expectation | Low | Low | §0 preflight throughput spike with 5 throwaway scenarios. **AS BUILT** the archetype control was removed outright, so a scenario is two clicks and a submit. UI quality flag surfaces individual fast-decision rows passively. |
| Pygame click coordinate mapping bugs | Medium | High | §0.2 preflight + 126-centroid pinning test. The `src/catan_rl/gui/` renderer's vertex/edge centroid tables are the single source of truth. |
| Fine-tune over-amplifies human signal (Gate 2 regression) | Medium | Medium | `human_weight=50.0` is configurable; diagnosis ladder § Gate 2 sweeps to 10-20×. Head-only fine-tune is the fallback if encoder updates are the issue. |
| User labels are inconsistent (e.g. preference shifts mid-labeling) | Medium | Medium | `quality_flag` + decision-time logging; spot-check at 100 scenarios. **AS BUILT** there is no archetype field to slice intent by — a preference shift is diagnosed from the picks and their timestamps. |
| Fine-tune catastrophically forgets gameplay (Gate 3 collapse) | Low | High | `WeightedConcatDataset` keeps heuristic samples in every batch; `n_steps=5000` is conservative; LR=5e-5 (1/6 of Step 3); head-only fine-tune is the fallback. |
| Converter produces obs that diverges from training-time obs | Low | High | `tests/unit/labeling/test_to_shard.py::test_row_obs_equals_the_encoder_on_the_replayed_state` is the load-bearing pin — converter and `obs_encoder.py` share code paths; any drift fails the test. |
| Setup-agreement metric is too easy to game | Medium | Low | Top-1 corner match is computed on a held-out 20% of scenarios the model never trained on; gaming requires memorizing the held-out split, which the train/val split prevents by construction. **AS BUILT**: the split is by `game_seed` and is applied by the CONVERTER, which writes only the train half into the shard and names the withheld seeds in the manifest — "never trained on" is therefore a property of the checkpoint, not an assumption about the eval script. |
| §9 30% top-1 calibration is wrong | Medium | Low | If pre-fine-tune BC baseline measures > 25%, plan revises the gate upward to `baseline + 0.10`. Measurement-driven, not a fixed number. |

---

## 12. STOP/RESUME points

| Where | What to verify | Human decision |
|---|---|---|
| **Pre-labeling smoke** (after scaffolding lands) | **DONE (2026-08-10, D1).** 5 throwaway scenarios end-to-end under `SDL_VIDEODRIVER=dummy`: rows well-formed at `schema_version` 2 with `source="tool"` / `ruleset="R0"`; snake order `[0,1,1,0]` then a fresh board seed at pick 5; vertex- and edge-click index maps verified round-trip in both directions; a truncated trailing line repaired by `repair_jsonl` (26 bytes) and the session resumed with all 5 rows intact. No pointer-arch drift surfaced; the 78-test labeling suite stayed green. The remaining human-in-the-loop half is the owner clicking a real board. | **Approve labeling kickoff.** |
| **After 50 labeled scenarios** | Hand-inspect 5 random rows. Check: recorded settlement+road match the user's intent? Decision times in the 30s-180s range? | OK → continue. NOT OK → fix bugs before more data is collected (the bad 50 may be salvageable or may need to be discarded; decide per-row). |
| **After 100 labeled scenarios** | Spot-check 10 rows manually for data quality + schema correctness. Run `convert_labels_to_bc_shard.py` end-to-end. Confirm `BcDataset(data_dir=...)` loads without exceptions. | OK → continue to 200. NOT OK → fix converter; possibly re-label. |
| **After 200 labeled scenarios** | Validation-only use is unlocked. The plan can commit to BC fine-tune integration. | Decide: continue to 500 (production fine-tune dataset) OR stop at 200 for validation-only use. |
| **After 500 labeled scenarios** | Run end-to-end BC fine-tune pilot. Measure pre-fine-tune vs post-fine-tune top-1 settlement match on the 20% val split. Run heuristic-WR eval (Gates 2 + 3). | **PASS Gate 1+2+3 → promote fine-tuned BC to Step-4 anchor warm-start.** **FAIL Gate 1 → diagnose per §9 ladder.** **FAIL Gate 2 or 3 → drop `human_weight` or head-only fine-tune; retry.** |
| **Final gate evaluation** | Gates 1, 2, 3 green with N=3 seeds | Approve promotion; archive fine-tune checkpoint; document setup-agreement delta in `MEMORY.md`. |

---

## 13. Carry-forward from project conventions

Decisions inherited from `CLAUDE.md` + `v2_step3_bc.md` + `v2_step4_ppo.md` + `v2_step5_mcts.md`:

- **TDD discipline**: tests-first per module (the Step-3 BC convention; Step 4 + Step 5 carried it forward). Step-3 BC's tests-first surfaced two real bugs (silent action filtering, setup-phase `setup_step` inference); this plan inherits the same risk class and the same discipline.
- **Pre-commit green** (ruff + mypy) is a per-PR requirement.
- **Commit size cap ~500 LOC** where possible; the file layout in §7 naturally chunks into 4-5 commits per the package boundaries.
- **No `Co-Authored-By` AI trailers** in commits or PRs.
- **Branch convention**: `feat/setup-labeling-tool` (this work); follow-up commits use the same parent slug per CLAUDE.md §12.
- **CLAUDE.md rule 8** (no `gui/` imports from RL paths): `labeling/` is outside the RL ring and is **explicitly allowed** to import `gui/`. The rule prohibits `bc/`, `policy/`, `env/`, `ppo/`, `selfplay/`, `eval/` from importing `gui/`; `labeling/` is in scope for the carve-out. This plan does not change rule 8 — it relies on the existing scope boundary.
- **No new .md docs unless asked** (CLAUDE.md global rule 14): this plan is the only new doc; `MEMORY.md` gets a one-line entry after promotion; `README.md` is not touched until the user asks.
- **1v1 ruleset preservation** (CLAUDE.md project goal): the labeling tool is **read-only** w.r.t. the engine and ruleset. It uses `catanGame(render_mode=None)` and `compute_action_masks(...)` without modification. Any future change to the engine that affects setup-phase legality (vertex adjacency, port placement, snake draft order) requires a schema_version bump in the JSONL and a re-validation pass on the converter.
- **Phase B compute fallback** (Step 5 §7 pattern): this plan is M1 Pro CPU-feasible end-to-end; no A100 fallback needed. The bottleneck is human labeling time, not compute.

---

## Provenance

- Base motivation: the (removed) v1 Monte-Carlo setup-pretrain plan (v1 Monte-Carlo-only ancestor of this idea). The v2 design swaps MC rollouts for human labels; the rest of the structure (setup-phase focus, encoder-shared head-targeted fine-tune, KL-regularised merge back to the live policy) carries forward in spirit.
- BC plan that this fine-tune layers on top of: `docs/plans/v2_step3_bc.md`. The fine-tune is gated on Step 3's Gates 1+2+3 green per §0.
- PPO plan that consumes the fine-tuned BC checkpoint: `docs/plans/v2_step4_ppo.md`. The fine-tuned `checkpoints/bc/best.pt` becomes the Step-4 piKL anchor + warm-start, replacing the heuristic-only BC checkpoint after promotion.
- MCTS plan that downstream consumes the Step-4 anchor: `docs/plans/v2_step5_mcts.md`. Not directly affected by this work, but the setup-pretrain improvement propagates through Step 4 → Step 5.
- 1v1 ruleset reference (load-bearing for all setup-phase invariants): `docs/1v1_rules.md`.
- Existing GUI renderer reused via thin adapter: `src/catan_rl/gui/board_renderer.py` (allowed import per CLAUDE.md rule 8 scope carve-out).
- Mask single source of truth: `src/catan_rl/env/masks.py`.
- Obs encoder single source of truth: `src/catan_rl/policy/obs_encoder.py`.
- BC dataset format target: `src/catan_rl/bc/loader.py:_OBS_KEYS_FLOAT/_OBS_KEYS_INT/_MASK_KEYS` (lines 94-115).
- v1 setup-pretrain artefacts (informational, not load-bearing): `/Users/benjaminli/my_projects/catan_rl/src/catan_rl/rl/setup/` and `/Users/benjaminli/my_projects/catan_rl/scripts/train_setup.py`. The Monte-Carlo rollout heuristic is **not** ported; humans are the label source here.

---

**WAITING FOR CONFIRMATION**

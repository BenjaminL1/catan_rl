# Spec: setup-scorer-v4-and-deciding-exam — close the clear-pick gap, certify on untouched data

**Status: RATIFIED (2026-08-24) — BINDING. Owner ratified in full view of the RISKS below and the standing generate-now-with-v1 alternative; supersedes the interview decision to grade v4 on the existing 279 picks.**

**Feature in one line.** Improve the setup scorer through a cheapest-first candidate ladder
(per-position weights → v4 features → draft-search), select on the existing picks, and CERTIFY
on a new prospective no-reveal session — with the win-rate probe re-run for whichever teacher
wins, before anything generates.

## Provenance

D4 exam FAILED on the clear bar alone (26/58 = 44.8% vs point≥0.70 ∧ WilsonLB≥0.50; the other
three clauses passed — the paired log-prob clause at ~9 SE, because u500's corner head is a
near-degenerate density). Miss clustering over the 169 DIFFERs: needed-builder 38.5%,
OWS-context 19.5%, grant-composition 15.4% (28.1% of clear misses), order-swap 10.7% (18/51
pos-2 misses vs 13% coincidence), unexplained 37.9%. Clear-bar by position: 66.7 / 25.0 / 29.4 /
42.1%. Council round (2 lenses + premise rider + cross-exam, all measurements independently
run): (i) the draft's exam-on-the-279 was CONTAMINATED three ways — features mined from,
weights fit on, and graded against the same rows (measured optimism of the fit channel alone:
+0.0633 nats CI [+0.0318,+0.0948], clear top-1 +3.5pp, with zero new features); (ii)
**per-position refit of the EXISTING v3 features, cleanly fit on the 292 pre-exam rows, moves
clear top-1 to 33/58 = 56.9% out-of-sample (paired Δ +0.1207, CI [+0.0121,+0.2293])** — the
grant-composition class lives substantially in position-varying weights (n_new_resources +0.18
→ +1.74 across positions; opponent_best_margin flips sign at pos 4), and the pre-existing
`n_hexes_x_second`≡`n_adjacent_hexes` degeneracy at pos 3-4 (within-example VIF ∞) dissolves
under it; (iii) the proposed `grant_hardness` was ~99% expressible from existing columns
(residual 0.012-0.024 — a third collinearity incident averted); the clip-gate OWS interaction
was example-constant at 55-63% of the decisions its story is about. This spec supersedes the
interview decision to grade v4 on the existing 279 picks: that reading protected labeler
blindness only; the model channels make a retrospective pass uninformative.

## Decisions (binding)

### V4-D0 — Clear-restricted self-consistency is measured FIRST (owner session, ~20 min)
One clarity-tagged replay session (~15-20 boards, `--replay-boards` protocol, `S`/`B` tags
live). Existing replay data cannot answer this (the clarity tag postdates it — a clear-restricted
read on it is empty by construction). The clear bar is charter-bound "revisable only upward", so
this is measurable now or never: if the owner's own clear-pick self-agreement is near or below
0.70, the bar may sit above the labeler ceiling and the owner re-decides the clause WITH that
data (a ratification-level decision, not an implementer one). Until measured, the spec records
plainly: the 0.70 bar rests on the unmeasured assumption that clear-tagged picks carry ~zero
labeler noise.

### V4-D1 — Candidate ladder, cheapest first; each rung can kill the next
- **L1 — partially-pooled per-position v3**: shared weight vector + per-position deviations
  under a heavier L2 (one new hyperparameter; convex; masked-softmax unchanged). Chosen over
  fully-free per-position fits (4.6 examples/parameter at n=292 — underpowered; measured
  log-prob non-significant and pos-2 worse). Dissolves the pos-3/4 degeneracy structurally.
- **L2 — v4 static features**, ONLY the corrected set: pip-scaled coverage split
  (builders/engine, cap 3/resource; replaces nothing — `n_new_resources` is KEPT, preserving
  `PILOT_FEATURE_NAMES`, AC3 continuity machinery, and the `own_value` convention); OWS
  conditionality as a RAW BILINEAR term (`new_coverage_pips_builders × engine_pips_after`) with
  BOTH main effects present (no clip gate, no fitted sigmoid; clip thresholds {6,8,10} only as
  a pre-registered sensitivity report); `adjacent_to_own_prior` with the hop-distance-2
  definition pinned by a hand fixture; `grant_wood_and_brick` (measured genuinely non-linear in
  existing columns: residual 0.74-0.76); `grant_hardness` ONLY as its orthogonalized
  partial-coverage remainder `Σ_{R: 0<own_prior[R]<3}(3−own_prior[R])·produces[R]`, and only if
  it survives V4-D2's identifiability suite.
- **L3 — draft-search (v4d)**: deterministic lookahead to draft end; beam K=8 ordered by the
  fitted static score with tie key `(−score, vertex_index)`; roads fixed to the road-head argmax
  (no road branching); node cloning via `copy.deepcopy` (measured cheaper than re-init, and
  `ScenarioGenerator.__init__` seeds the PROCESS-GLOBAL RNGs — a test pins that a full search
  leaves global RNG state unchanged); leaf = POV-NEUTRAL completed-set value under the pinned
  `CHARLESWORTH_V0` yield (the fitted choice-model is a beam prior, never the leaf — using a
  choice model as a value function double-counts the denial columns); documented as a heuristic
  ordering, not a game value (beam selected by a different criterion than the backup); root
  softmax temperature fit by grouped CV — and EVERY candidate on the ladder gets the same
  fitted-temperature treatment (parity). Fixture tests at K=2/depth≤2 with hand-computed
  backups; the full ~12-min exam pass behind an opt-in marker, never in `make test-unit`.

### V4-D2 — Fit protocol and the corrected identifiability suite
All candidates fit on the **292 pre-exam rows only** (the corpus v1's shipped artifact was fit
on, minus dedup → 272 effective; exact apples-to-apples), replay rows excluded as always.
Identifiability suite, all thresholds named: (a) exact-collinearity probe kept at <1e-9; (b)
NEW near-exact bound: within-example relative residual ≥ 0.10 for every new column, PER
POSITION over the positions the column claims; (c) NEW effective-example floor: every column
must have non-zero within-example variance in ≥25% of examples at its claimed positions; (d)
VIF is computed WITHIN-EXAMPLE-CENTRED and PER-POSITION and PUBLISHED as a measurement with
caveats, not bound (the core pip block reads 40-75 structurally — a bound would outlaw the
ratified design). Riders: `_seed_folds` refuses `k<=0` cleanly (live ZeroDivisionError at
`fit.py:312`); the settlement head gains the same grouped-CV out-of-sample report the road head
already has, and grouped-CV NLL is the feature-selection headline.

### V4-D3 — Two-tier exam; selection is cheap, certification is clean
- **Tier 1 (retrospective, the 279): KILL-ONLY + SELECTION.** Graded in a new
  `exam_mode="retrospective"`: `report["passes"]` forced false, `gate_eligible: false`, the
  measured optimism (+0.0633 nats / +3.5pp clear) printed in the report body. Its one power: it
  selects the SINGLE PRIMARY candidate (leakage biases toward passing, so a kill is trustworthy
  and selection spends contaminated data on the one thing contamination cannot corrupt). No dev
  number may be cited as an exam result anywhere.
- **Tier 2 (prospective, DECIDING): one new session of ≥200 picks, `--no-reveal`,** labeled
  AFTER the primary candidate's artifact is frozen (git-committed, version-stamped, sha recorded
  here). Sized by the false-pass table (at ~21% clear rate: n=100 → 20% false-pass at true
  p=0.60 — refused, and it fails the ratified `MIN_FRESH_PICKS=150` at clause 1 anyway; n=200 →
  8.6%). All four D4 clauses at their ratified values; ONE candidate at full α; adding picks
  after seeing any part of its report is forbidden; a family decision record lists both tiers'
  reports and the selection. The single-arm control is satisfied by construction and the report
  says `divergence_status: "untestable_single_arm"` — never a vacuous `arms_divergent: false`.
- **Grading mode**: `evaluate_gate` gains `blind_forward` grading (records this amendment, keys
  `relational_weights` by the CANDIDATE artifact's version — whitelist extended to the new
  columns — and leaves stamp-based D6 grading the default). The v3-graded exam JSON is
  committed BEFORE any `FEATURE_VERSION` bump (else 44.8% becomes unreproducible at HEAD).
  Version axes: `feature_version` bumps only if L2/L3 wins selection; artifact `version` = `v2`
  (static) / `v2d` (draft-search), filenames to match; both loadable at HEAD, pinned by test.
- **Named open risk (not cleared):** cross-session carryover — the owner has seen v1 reveals on
  156 boards; a blind deciding session makes that anchoring unmeasurable, not absent.

### V4-D4 — Kill bar rebased on honest data
Counter = picks graded in `blind_forward` mode only (`kill_bar.basis: "blind_forward_picks"`).
Under the pre-exam fit the 279 ARE blind-forward for every ladder candidate, so the bar arms at
~479 cumulative on the first deciding run; metric unchanged (picks-2-4 paired log-prob).

### V4-D5 — Unlock = deciding-exam PASS + probe re-run + owner vehicle decision
Synthetic generation unlocks only when: the primary candidate passes Tier 2, AND the
forced-opening ΔWR probe is RE-RUN with that exact artifact (the +6.7pp banked number certified
v1's openings, not the winner's; a large negative kills generation regardless of exam), AND the
owner then makes the D7 vehicle choice (synthetic fine-tune vs setup-node search priors)
informed by the probe. No teacher generates that was not probed.

### V4-D6 — Report/plumbing riders
Per-position clarity breakdown added to the report; the no-reveal row-stamping rider from the
draft is DROPPED (the manifest join demonstrably resolves all 279; row stamps would amend
ratified AC4 for no gain); annotations.jsonl remains read-only evidence.

## Non-goals
No synthetic generation, no engine changes, no training runs, no pass-bar changes (bars,
MIN_FRESH_PICKS, clear-bar clauses all at ratified values), no owner-row mutation, no third
candidate after any report is seen, no fitted nonlinear gates (linear-in-parameters family
only).

## Acceptance criteria (the /dev-loop gate is the authority)
1. Full gate green; TDD per repo convention (failing test first per behavioral change).
2. Identifiability suite implemented with the named thresholds; the pre-existing pos-3/4
   degeneracy resolved (structurally by L1, explicitly in any pooled variant).
3. `exam_mode`/`blind_forward`/`gate_eligible`/`divergence_status`/`kill_bar.basis` fields
   exist and are pinned; retrospective mode provably cannot emit `passes: true`.
4. v3 exam JSON committed; both artifacts loadable at HEAD with distinct versions.
5. v4d: global-RNG-unchanged test; POV-neutral leaf pinned by fixture; K=2 hand-computed
   backup fixture; full pass opt-in only.
6. AC3 continuity green (pilot machinery intact); docs sync per CLAUDE.md §6 (roadmap +
   setup_labeling.md sections describing the exam).
7. The fine-tune/vehicle assumption stays out (import-graph test still green).

## RISKS — open, NOT cleared (council + premise rider, carried)
**Pre-mortem (rider):** a "pass" graded on the study guide unlocks generation; the teacher that
generates was never the teacher probed; the student ties again and nobody can say why. The
two-tier design, the probe re-run, and the single-primary rule answer the named channels —
answers are design, not proof. Sub-risks standing: the 0.70 bar may exceed the labeler's own
clear-pick ceiling (V4-D0 measures it; until then it is an assumption); carryover anchoring in
the deciding session is unmeasurable by construction; the per-position discovery's clear-subset
comparison was itself chosen post-hoc (it enters through the clean protocol like everything
else); interpretability decays as interactions stack (weights published with per-position
identifiability caveats, never as clean theory).
**The standing alternative (rider, judged not clearly weaker on direction):** generate NOW with
v1 — the only win-denominated measurement (+6.7pp, CI [+3.8,+9.6]) already passed, and the
failed clause is an agreement metric. Rejected by the owner's "focus on improving the formula
first", and by the annotations documenting SYSTEMATIC teacher bias (OWS, plow, no-wheat) that a
corpus would encode at scale — but recorded here as the road not taken, re-openable if the
ladder stalls.

## Amendment A1 (2026-08-25) — post-FAIL adjudications, owner-ratified

The first /dev-loop run against this spec ended **FAIL** (nothing landed; all work sits
uncommitted on `feat/setup-scorer-v4-and-deciding-exam`). Tier-1 retrospective screens
(kill/select only, per V4-D3): L0 44.8% clear / CV-NLL 1.972 → L1 50.0% / 1.871 →
**L2 65.5% (38/58) / 1.666 — SELECTED PRIMARY**, frozen as
`data/setup_phase/scorer_weights_v2.json` (file sha256
9e07739b232155bbccd93fc0fa11ea645060cd26042ccde7b7e4ef8a23349584, verified 2026-08-25;
committed at a199ef9 as fcf07666706d61c9b6f96906d38959766bc9915dec80544af7fda3b13477b214
— the pre-commit end-of-file hook appended one trailing newline at commit time; stripping
it reproduces 9e07739b… exactly, so the weights are byte-identical;
re-frozen once via the freeze script's overwrite hatch during the run's fix passes,
fit_date 2026-08-25T01:09:30Z — legitimate while `tier_2_status` reads NOT RUN, since no
pick has been graded against any earlier sha); L3 draft-search 25.9%, killed. The owner adjudicated
the three questions the FAIL left open:

1. **L3 temperature — refit properly.** The implementer fit L3's root softmax temperature
   IN-SAMPLE, violating V4-D1's fitted-temperature parity clause, and
   `docs/plans/v2/setup_strength_roadmap.md` claims a grouped-CV fit that does not exist.
   The L3 kill verdict is **VOID until** the temperature is refit by grouped CV (folds
   grouped by `game_seed`, the same protocol every rung gets) and the screen re-run; the
   false doc claim is corrected in the same change. If the refit flips the family decision,
   the selection record is regenerated and the run STOPS for owner review before any
   refreeze — the frozen v2 artifact is not replaced by an implementer decision.
2. **Version axis — the `settlement_design` dispatch is RATIFIED** (supersedes V4-D3's
   sentence "`feature_version` bumps only if L2/L3 wins selection"). `FEATURE_VERSION`
   stays the base-design tag; each artifact names its settlement design; v1 and v2 both
   load at HEAD, pinned by test — AC4 strengthened, not weakened: both artifacts stay
   loadable indefinitely, not merely until the next bump. Ratification is conditional on
   scrubbing every comment or doc line that presents the deviation as having been
   spec-conformant when written — the deviation was real and is legalized HERE, not
   retroactively denied.
3. **Tier-2 path — iterate first.** The deciding session (V4-D3 Tier 2) is DEFERRED behind
   one owner iteration round over the L2 primary's clear-miss boards. Owner's stated reason,
   recorded verbatim in intent: *"some of the picks I felt were obvious at the time I had
   second thoughts on"* — the clear tags themselves carry noise, so each reviewed miss
   resolves to exactly one of (a) a miss-class annotation → v5 feature candidate, (b) a
   concession (the formula's pick was right), or (c) a clarity re-adjudication
   (clear → close). All three land as owner-authored entries in `annotations.jsonl`;
   **original label rows are never mutated** (the Non-goals stand), and any re-scored
   effective clear rate is a REPORT overlaying annotations, never an edit to the store.
   No pass bar changes; the false-pass sizing of Tier 2 is unchanged.

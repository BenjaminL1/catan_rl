# Spec: miss-review-and-clarity-ceiling — harvest v5 features, measure the clear ceiling, and stop citing a rate that cannot move

**Status: RATIFIED (2026-08-27) — BINDING. The owner ratified in full view of the open
CHALLENGES at the foot of this file: the unmeasurable Part-A carryover named in the
pre-mortem, and the standing build-nothing case, neither of which is cleared.**

**Feature in one line.** Two SEPARATE sittings: a read-only viewer over the frozen primary's
20 clear-misses that harvests v5 feature evidence, and — later, on fresh boards — the ratified
`--replay-boards --no-reveal` protocol that measures the owner's clear-restricted
self-consistency. The re-scored clear rate that motivated the round is DROPPED as an output,
because it is null in expectation.

## Provenance

Authorised by Amendment A1.3 of `setup-scorer-v4-and-deciding-exam.md` (owner-ratified
2026-08-25). The owner's stated motivation, verbatim: *"we iterate for decision 3 since some
of the picks i felt were obvious at the time i had second thoughts on"*.

A first design — review all 58 clear picks shuffled, blind re-pick, blind clarity re-tag,
then reveal, then adjudicate — was written and **withdrawn by the planner** after a council
round (baseline-reviewer + drift, both MODE: ADVISE) and a premise rider independently killed
it. Every number below was reproduced by three agents and by the main session against the tree
at `b6dec14`; none is quoted from a doc.

**Why the first design was withdrawn (the load-bearing arithmetic).** If the owner re-tags
`clear`→`close` at rate *r* independently of whether the formula hit, the corrected rate is
`38(1−r) / [(38+20)(1−r)] = 38/58 = 0.6552` — **for every r**. Simulation at r = 0.10 / 0.20 /
0.30 / 0.40 returns 0.6551 / 0.6554 / 0.6549 / 0.6551. The blinding introduced to defeat the
review-selection ratchet mathematically guarantees the headline output equals the number
already in hand. What remains is a noise channel: at r = 0.20 there is an **8.9%** chance the
point estimate crosses 0.70 by chance alone, on a clause `gate.py` marks "revisable only
upward". Three further findings are each independently disqualifying:

- **The reveal is refused at four layers, deliberately.** `session.py:327` raises on a replay
  row carrying scorer fields; `ui.py:329` returns `None` from `_scorer_payload` on any replay
  board; `label_setup.py:171` is a `parser.error` on `--replay-session` + `--scorer-weights`,
  its comment naming this exact contamination; documented in `setup-scorer-and-blind-reveal.md`
  D0 and `setup_labeling.md`'s `PHASE_REPLAY_NOTICE` section.
- **The frozen primary cannot drive a reveal at all.** `scorer_weights_v2.json` is
  `kind: pooled_per_position` and carries **no road head**; `label_setup.py:189` refuses
  pooled artifacts in reveal mode. Revealing v1 instead would audit a superseded model.
- **The sitting is ~136 decisions, not 58.** The 58 clear picks live on 34 `game_seed`s with
  all four positions labeled (136 rows, **78 non-clear collateral**); `session.py:220-233`
  abandons a board when a position is missing from the replay plan, so there is no
  fast-forward. `_load_replay_plan` also takes ONE source session; the 58 span four. And
  **41 of the 58 share a board with another clear pick**, so pick-level shuffling can present
  position 4 of a board before position 1 of the same board — leaking the completed draft
  into the supposedly blind re-pick.

**The motivating worry is also weaker than assumed.** The store already holds 44 linked
replay pairs (session `1c49177d`); linked settlement self-agreement is **32/44 = 72.7%**,
already ABOVE the 0.70 bar. The clear-RESTRICTED ceiling is genuinely unmeasured (only 1 of
the 44 source rows was `clear`-tagged) — unmeasured, not measured-and-bad. The reading that
the owner's zero `B` presses across 44 replay boards proves the clear tag collapses on
re-presentation does **not** survive: 43 of those 44 sources were already `close`, so ~1 clear
tag was the expectation and 0 was observed. That is one data point.

## Decisions (binding once ratified)

### D0 — Stale-doc repair ships FIRST and is independent of everything else
Three artifacts assert the corpus holds no linked replay pairs when it holds 44, and one
asserts a row count superseded by 323 rows:
`docs/plans/v2/setup_strength_roadmap.md:202` ("the corpus holds no linked pairs" — while the
SAME FILE records the truth at :631-637), the `n = 0` cell and following prose in
`docs/plans/v2/setup_labeling.md`, the corresponding `CLAUDE.md` claim, and
`tests/unit/setup_phase/test_regression_continuity.py:36` ("corpus holds 292 rows" vs 615 —
in a docstring whose own closing line reads *"a stale number here is worse than none"*).
This is the same defect class that voided the L3 verdict under A1.1, already present in the
tree. It is repaired in this slice regardless of what else is built, and the repair states the
live `linked` figure (32/44) alongside the banked `free_replay` 35% with both estimator names.

### D1 — PART A is a READ-ONLY viewer over the 20 clear-misses; it writes NO label rows
Enumerate the misses by re-grading the 58 fresh `clear` picks with the frozen primary through
`LoadedArtifact.pick_grades` — the same arithmetic the committed screen ranked by, never a
hardcoded list (the screen stores only aggregates, so the set MUST be re-derived; it
reproduces 38/20 exactly). Present each board with the owner's pick, the formula's pick, and
the formula's probabilities. **No re-pick, no blinding, no shuffle, no writes to
`scenarios.jsonl`.** Contamination cannot corrupt this use: it is feature SELECTION, the one
job V4-D3 already reasons is safe on contaminated data.

Scope is the 20 misses as A1.3 authorises — NOT the 58. Once no rate is produced, reviewing
hits buys nothing, and widening the write surface past A1.3 is the ratification-level
deviation A1.2 had to legalise after the fact.

### D2 — Part A's output is a review-session artifact, NOT `annotations.jsonl`
The tool writes one `runs/analysis/miss_review_<session_id>.json`: the enumerated boards, the
owner's per-board keystroke, and the identity stamps (artifact sha256
`9e07739b…3349584`, labels sha256, git sha with the `-dirty` suffix convention its sibling
stampers use). **`annotations.jsonl` stays hand-authored** — A1.3 calls it owner-authored and
V4-D6 calls it read-only evidence, and the annotations that produced the v4 feature set came
from the owner describing boards in prose, not from keystrokes.

This deliberately avoids four blockers a machine-written annotation store would hit, all
verified: 7 of the 8 existing rows carry **truncated 8-char `scenario_id`s** (exact-match
resolves 1/8; prefix-match creates a second spelling of an identity key); there is no
`scorer_version` field, and one row (`2506ac22`) is a v1 verdict on a pick the v2 primary now
HITS; the proposed new `kind` would duplicate the existing `scorer_miss` and
`hindsight_concession`; and 4 of the 58 are already annotated. A schema bump with no reader is
theatre — if a machine-read annotation store is ever wanted it needs `append_annotation` /
`load_annotations` beside the existing store functions with required-field validation, and
that is not this slice.

### D3 — NO re-scored clear rate is emitted, and citation is made impossible, not discouraged
The artifact MUST NOT contain a key that a reader could mistake for the ratified clause. Its
emitted key set is **disjoint** from `pass_clauses ∪ {"passes", "satisfied",
"clear_top1_bar"}`, pinned by a test in the manner `test_gate.py` already pins the clause set.
It re-emits verbatim from the report it derives from: `gate_eligible: false`,
`exam.mode: "retrospective"`, and the exam note that no number there may be cited as an exam
result. These 58 picks ARE the Tier-1 retrospective set; a re-score of them cannot outrank
them.

If a quantitative read is ever wanted from a clarity re-adjudication, the admissible statistic
is the **differential re-tag rate** (misses vs hits) with a two-proportion CI — the quantity
that is *not* null under the blinding assumption — never the re-scored rate. Recorded here so
a later reader does not re-derive the rejected one.

### D4 — PART B measures the clear ceiling with the RATIFIED instrument, on FRESH boards
A separate sitting, after Part A's artifact is written: `--replay-boards N --no-reveal` with
the `S`/`B` keys live, sourced from a session holding clear-tagged rows. This is V4-D0's
protocol unchanged — no new mode, no reveal exception, rows the `linked` estimator can
honestly consume. It measures the tag PROSPECTIVELY rather than re-litigating a past one.

**The two sittings must not fuse.** The reveal Part A needs is exactly what Part B's
measurement forbids, and that refusal is ratified in four places. Part A's artifact is written
to disk before Part B begins.

### D5 — `replay_of` is NOT overloaded
Had Part A written replay rows, `consistency.pair_replay_rows` would have absorbed them into
the `linked` estimator, whose `ESTIMATOR_BIAS` string asserts *"unbiased: forced-original"* —
false for reveal-exposed rows, and the pool would have gone from 44 D0-protocol pairs to 76%
contaminated. D1 avoids this by writing no label rows at all. If any future variant does write
them, it uses a DISTINCT field (`review_of`, or `replay_kind`), and `pair_replay_rows` filters
on it defaulting to D0-only — a second field is cheaper than an honest widening of `linked`.

### D6 — Record that this round can make Tier 2 HARDER
The Wilson-LB clause gets strictly harder as the clear subset shrinks: at today's 20.8%
clear-tag rate, n=200 yields 42 clear picks and needs a 0.714 point estimate; at 15% it needs
0.700 of 30; at 10%, **0.750** of 20; at 5%, **0.900** of the `MIN_CLEAR_PICKS` floor of 10.
The stated purpose of this round is to make the owner tag `clear` more conservatively. Either
Tier 2 is re-sized against a projected post-review clear rate with the reasoning recorded, or
the spec states plainly that n=200 now under-powers clause 4. No bar is amended either way.

### D7 — "No row was mutated" gets a witness
`data/labels/` is UNTRACKED in git (not ignored — never added), so the A1.3 guarantee that
original rows are never mutated currently has no external witness. Part A stamps a pre- and
post-run sha256 of `scenarios.jsonl` into its artifact. The tool opens the store read-only.

### D8 — Residual findings: one rides, on its TRUE reason
Fold in ONLY the `labels_sha256` identity finding, justified correctly: the corpus split is a
function of `sessions/*/manifest.json`, which `fresh_exam_picks` reads via
`session_metadata(data_dir)` and the identity hash does not cover — a manifest edit changes
the exam population invisibly. The planner's original justification ("this tool adds rows")
was **wrong**: adding rows is already caught by the existing hash, and this slice adds none.
A wrong reason in the audit trail is worse than a deferral, because the next reader inherits
it as established. The other 3 SHOULD-FIX and 8 NITs from the `b6dec14` gate stay deferred:
they live in `run_v4_retrospective_screens.py`, which this slice does not touch. Note the four
committed screens carry no `provenance` block, so they read `reused_unstamped` and are never
refused today — the fix protects future runs, not past ones.

## Non-goals
No re-scored clear rate (D3). No writes to `scenarios.jsonl` or to existing rows in
`annotations.jsonl`. No new replay mode, no cross-session replay plan, no pick-level shuffle.
No reveal on any replay board. No change to any bar, `MIN_FRESH_PICKS`, `MIN_CLEAR_PICKS`, or
the pass clauses. No refit and no refreeze — `scorer_weights_v2.json` stays byte-identical. No
Tier-2 session, no synthetic generation, no training runs, no engine changes. v5 features are
NOT designed in this slice; this slice produces the evidence a later round would design from.

## Acceptance criteria (the /dev-loop gate is the authority)
1. Full gate green; TDD per repo convention (failing test first per behavioral change).
2. The 20 misses are re-derived through `LoadedArtifact.pick_grades` and reproduce the
   committed screen's 38/58 exactly; a test pins that the set is derived, never hardcoded.
3. A test pins that Part A's artifact key set is disjoint from the gate's clause keys, and
   that it carries `gate_eligible: false` and the retrospective exam note.
4. A test pins that Part A opens the label store read-only and that `scenarios.jsonl`'s
   sha256 is unchanged across a run.
5. `scorer_weights_v2.json` byte-identical (committed sha256
   `fcf07666706d61c9b6f96906d38959766bc9915dec80544af7fda3b13477b214`); `data/labels/**`
   unmodified; `src/catan_rl/engine/` untouched.
6. D0's stale-doc repairs land, and a grep shows no surviving "no linked pairs" / "292 rows"
   claim; docs sync per CLAUDE.md §6.
7. The import-graph test stays green (the scorer's vehicle-neutrality is unaffected).

## RISKS — open, NOT cleared

**Pre-mortem (premise rider, carried verbatim in substance).** A year on, the synthetic corpus
was generated from a teacher that never passed a clean exam, the fine-tuned champion tied its
predecessor, and nobody can say why. Walking backward: a miss-review shipped that revealed the
formula's answer on the clear boards; the owner learned, board by board, which positions the
formula handles badly; the report's re-scored figure read as "the clear bar is cleared once
label noise is removed"; Tier 2 was re-scoped from deciding to confirmatory and shrunk below
`MIN_FRESH_PICKS`; it then passed — because the `S`/`B` keystroke had been calibrated against
the scorer eight months earlier, amplifying the cross-session carryover V4-D3 named as
"unmeasurable by construction". Generation proceeded on a teacher whose systematic OWS / plow /
no-wheat biases the owner had himself documented, and which a corpus encodes at scale.
**The load-bearing choice in that story is fusing the reveal and the clarity question into one
sitting on the only 58 clear picks in existence.** D1/D3/D4 answer that channel by splitting
the sittings and deleting the rate — answers are design, not proof. The carryover from Part A
into any later session remains real and unmeasurable; Part A still shows the owner 20 boards
with the formula's reasoning on them.

**The opposite case (premise rider; judged not clearly weaker on direction).** Build nothing.
`annotations.jsonl` holds 8 hand-written rows, and those 8 rows are the documented origin of
the v4 feature set that moved clear top-1 from 44.8% to 65.5%. Eight boards, by hand, no tool.
The marginal cost of a ninth is roughly zero — open the board, look, write prose. Meanwhile the
residual is already 37.9% "unexplained", and the last two proposed features turned out ~99%
expressible from existing columns, so there is real reason to think the well is dry. Against
this: it measures nothing, and V4-D0's contingency stays unfired. Recorded as the road not
taken, re-openable if Part A's harvest comes back thin.

**Standing sub-risks.** The clear-restricted ceiling may come back below 0.70, in which case
the bar sits above the labeler ceiling and the owner faces a ratification-level re-decision of
the clause — V4-D0 authorises exactly that, with data. Part A's harvest may produce no new
feature class, which is a real outcome and must be reported as one rather than padded. And the
20 misses are a small, position-skewed sample (10 of 20 at draft position 4), so a class seen
twice there is not yet a class.

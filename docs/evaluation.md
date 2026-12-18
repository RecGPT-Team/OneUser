# Read a OneUser evaluation

Run the [four quickstart commands](../examples/quickstart/README.md) first.
Each scoring command prints the location of `headline.json`. Its sibling
`report.json` contains the counts behind the summary.

## Trace inputs

| Mode | What advances the visit | What the evaluator reads |
|---|---|---|
| Replay | The recorded action after each prediction | `replay_traces.jsonl`, one row per scored state with prediction and ground truth |
| Rollout | The simulator's action in the interactive environment | `rollout_traces.jsonl`, one row per simulated episode, plus the reference sessions in `references_path` |

`episode.jsonl` is the detailed Rollout attempt log. Score
`rollout_traces.jsonl`. The evaluator writes the matched references and
simulated episodes together in `traces.jsonl`.

## Follow a score back to the decisions

Check the validity flags in the Replay trace and compare the predicted
action with the logged action. A valid action can still disagree with the
shopper's choice. Inspect `l1.macro_action_f1.per_class` for each action.

For a mispredicted click, compare `gt_target_item_id` and `pred_target_item_id`.
When both IDs exist they take precedence over an identical title. The scorer
falls back to a title match if the ID pair is unavailable and both titles
are present. Review clicks require matching target aliases.

## Headline metrics

Arrows show the preferred direction. The
[headline mapping](../src/oneuser/evaluation/report.py) selects a specific
field from each detailed report.

| Level | Metric | Meaning |
|---|---|---|
| L0 | RVA ↑ / OVA ↑ | Share of executable predictions in Replay / Rollout. Check parsing, action legality and target resolution. |
| L1 | F1 ↑ | Macro F1 over recorded and valid predicted action classes. |
| L1 | Acc ↑ | Mean exact accuracy across supported non-scroll ground-truth classes. |
| L2 | DM-JSD ↓ | Jensen–Shannon divergence of detail-visit decisions across return, cart, buy, end and open visits. |
| L2 | TE ↓ | Absolute difference in mean executed policy steps per episode. |
| L3 | PF ↑ | Behavioral fidelity averaged over eligible cohort schemes. |
| L4 | ΔCTR ↓ | Absolute gap between simulator and reference clicks per executed feed action. |
| L4 | ΔACR ↓ | Absolute gap in add-to-cart actions per click. |
| L4 | T-JSD ↓ | Jensen–Shannon divergence of terminal outcome distributions. |

[Action metrics](../src/oneuser/evaluation/metrics/l1.py) · [Visit metrics](../src/oneuser/evaluation/metrics/l2.py) · [Cohorts](../src/oneuser/evaluation/metrics/l3.py) · [Funnels](../src/oneuser/evaluation/metrics/l4.py)

## Check coverage before comparing runs

1. In Replay, compare `steps` and `l0.outputs` with the expected number of
   scored states. A retained row with a missing or invalid prediction still
   contributes to class support. Absent rows reduce coverage.
2. In Rollout, compare `real_episodes`, `sim_episodes`, `ground_truth_audit`
   and `rollout_failures`. Each simulated session needs an eligible reference.
   The evaluator scopes references to the simulated session IDs. Check for
   missing simulations against the intended population separately.
3. Read `l4.funnel.counts` to verify the count-rate denominators. The main
   funnel includes failed episodes. `funnel_completed` is a separate diagnostic.
4. Keep `null` values distinct from zero. PF needs at least two qualifying
   cohorts in a scheme, each meeting the default minimum of 30 on both sides.
   See `l3.skipped_schemes`.

## Public benchmark

For [RecAgent, A/B Agent, STA, OPTD, RecVerse and AlignUSER](../examples/userarena/training_free/README.md),
use the dedicated `infer` and `score` commands. The runner checks the source of the
imported modules, native completion records and cohort order. Check the session, state and click counts
in `coverage.json` before comparing scores.
STA, OPTD and AlignUSER share [Rollout action parsing and history updates](../examples/userarena/training_free/alignuser.py).
The [native trace converter](../examples/userarena/training_free/methods/traces.py)
retains rejected attempts for scoring. Only executed actions enter the next prompt.

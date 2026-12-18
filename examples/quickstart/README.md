# Replay and Rollout on two synthetic visits

Use the [sample visits](../../src/oneuser/assets/bbox_logs/references.jsonl)
to compare logged actions with the choices of the built-in `DemoGenerator`.

## Run the example

From the source root, install OneUser with `python -m pip install -e .`
on Python 3.10+. The commands below run offline on CPU.

```sh
oneuser run examples/quickstart/replay.yaml
oneuser run examples/quickstart/rollout.yaml
oneuser run examples/quickstart/score_replay.yaml
oneuser run examples/quickstart/score_rollout.yaml
```

Each command prints the path of its result. All paths in the table are relative to
`runs/quickstart/`.

| Command config | File to inspect |
| --- | --- |
| [replay.yaml](replay.yaml) | `replay/run.json` |
| [rollout.yaml](rollout.yaml) | `rollout/run.json` |
| [score_replay.yaml](score_replay.yaml) | `scores/replay/headline.json` |
| [score_rollout.yaml](score_rollout.yaml) | `scores/rollout/headline.json` |

## Compare the traces

Replay predicts an action at each logged state and advances with the
recorded action. Compare the two in `replay/replay_traces.jsonl`.
Rollout executes the generator's choices. Inspect each attempt in
`rollout/episode.jsonl` and each episode in `rollout/rollout_traces.jsonl`.

Both scoring commands read the generated traces. Rollout also uses
`references_path` to match simulated visits to the original sessions.
See [the evaluation guide](../../docs/evaluation.md) for metric definitions.

## Run again

Repeat the two scoring commands to replace the reports. For new traces,
move `runs/quickstart/` aside first. Replay and Rollout each need a new
output directory. Paths resolve relative to the YAML file.

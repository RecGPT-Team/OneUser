# Step through a visit in Python

These examples use the [bundled assets](../src/oneuser/assets).
Run them in order in a Python shell after installing OneUser. The
[test suite](../tests/README.md) runs the same snippets with `doctest`.

## Inspect the current page

Start a catalog visit and ask the environment which items the shopper can
click. The action specification changes with the page and observation mode.

```pycon
>>> from oneuser import Action, InteractiveEnvironment, load_catalog_session
>>> visit = load_catalog_session()
>>> env = InteractiveEnvironment(modality="text")
>>> view = env.reset(visit, seed=42)
>>> view.page
'feed'
>>> click = next(a for a in env.available_actions() if a.name == "click")
>>> click.parameters["item_id"]
['flask', 'tote', 'cup', 'linen']

```

Use an advertised item ID to open the flask. A [Transition](../src/oneuser/types.py)
contains the next observation and the action that actually executed.

```pycon
>>> result = env.step(Action("click", {"item_id": "flask"}))
>>> result.executed.name, result.observation.page
('click', 'detail')
>>> result.observation.state["current_item_id"]
'flask'
>>> result = env.step(Action("back"))
>>> result.observation.page
'feed'
>>> env.step(Action("end")).terminated
True

```

On rejection, check `result.reject_reason` and handle `result.executed is None`.
Stop on `terminated` or `truncated`. Use the runner for full experiments so
that attempted actions, including rejected ones, are recorded.

## Inspect the simulator's view

Compare the content blocks in each observation mode.

```pycon
>>> for mode in ("text", "gui", "multimodal"):
...     env = InteractiveEnvironment(modality=mode)
...     obs = env.reset(visit).simulator_view(mode)
...     print(mode, sorted({b.kind for b in obs.content}))
text ['text']
gui ['image']
multimodal ['image', 'text', 'video']

```

In GUI mode the simulator view omits visible and current item IDs. An
interactive click uses viewport pixels (`x` and `y`).

## Walk the recorded path

The second fixture visit consists of a scroll followed by an exit. The
[Replay cursor](../src/oneuser/runtime/replay.py) exposes the state **before**
the recorded action. Commit exactly once before requesting another state.

```pycon
>>> from oneuser import ASSETS, ReplayCursor, load_logged_sessions
>>> visits = load_logged_sessions(ASSETS / "bbox_logs" / "references.jsonl")
>>> cursor = ReplayCursor(visits[1])
>>> before = cursor.next_pre_action()
>>> before.observation.page, before.available_actions
('feed', ('click', 'scroll_down', 'end'))
>>> cursor.commit_ground_truth().ground_truth.name
'scroll_down'
>>> cursor.next_pre_action().observation.page
'feed'
>>> cursor.commit_ground_truth().ground_truth.name
'end'
>>> cursor.next_pre_action() is None
True

```

The [runner](../src/oneuser/runtime/runner.py) obtains a prediction before the
commit. For an accepted logged transition, it passes the recorded action to
the simulator's memory. The original prediction stays in the Replay trace.
The [walkthrough](../examples/quickstart/README.md) shows what changes when
the same generator is allowed to take its own action.

## Run the complete Replay

Run Replay on the bundled visits and read the step count and F1 score.

```pycon
>>> import json
>>> from pathlib import Path
>>> from tempfile import TemporaryDirectory
>>> from oneuser import Config, Evaluator, ReplayInput, run_replay
>>> data = ASSETS / "bbox_logs"
>>> scene = Config(mode="replay", dataset="logged", image_root=data,
...                data_path=data / "references.jsonl")
>>> with TemporaryDirectory() as tmp:
...     output = Path(tmp)
...     run = run_replay(scene, output_dir=output / "replay")
...     report = Evaluator().score(ReplayInput(run.traces), output_dir=output / "scores")
...     assert json.loads(run.manifest.read_text(encoding="utf-8"))["steps"] > 0
...     assert json.loads(report.headline.read_text(encoding="utf-8"))["F1"]["value"] is not None

```

For Rollout, use `run_rollout` and pass its `canonical_traces` plus the
reference file and model label to `RolloutInput`. See the
[evaluation guide](evaluation.md) for the distinction between trace files.

# Configure a OneUser run

`oneuser run` takes a YAML mapping. The [runner](../src/oneuser/runtime/runner.py)
loads one [Config](../src/oneuser/config.py), selects a mode and prints a local
result path when available. Relative paths and local Python factories resolve from
the directory containing the YAML file (`base_dir`).

## Pick a mode

| Mode | Inputs | CLI result |
|---|---|---|
| `rollout` (default) | A scene and a new `output_dir` | `run.json` with episode and attempt counts |
| `replay` | A logged dataset with recorded actions and a new `output_dir` | `run.json` with session and step counts |
| `evaluate` | `traces_path` and `output_dir`. Add `references_path` for Rollout. | `headline.json` |
| `prepare_sft` | `samples_path` with native teacher examples, dataset name and revision, and a new `output_dir` | Prepared dataset directory |
| `train_sft` | `samples_path` and `training_recipe` on a training worker | Training manifest |
| `train_optd` | Optional `training_recipe`. Defaults to the [single-process OPTD recipe](training.md#paper-optd). | Checkpoints under the recipe's `output_dir`. |
| `train_opd` or `train_rl` | `training_recipe` and the [worker settings](training.md) | Training manifest |

The [quickstart](../examples/quickstart/README.md) pairs each run with a
scoring recipe. Update `traces_path` if you move the traces.
Replay and Rollout require fresh output directories. Evaluation can overwrite
its own reports.

## Choose a source

| `dataset` | What OneUser reads | Example |
|---|---|---|
| `catalog` (default) | `catalog.json` and media under `scene_assets`. One synthetic visit, with a configurable `feed_layout`. | [Sample catalog](../src/oneuser/assets/catalog.json) |
| `logged` | A JSONL file at `data_path`. `data_schema: auto` selects a loader from the first nonblank record. | [Replay recipe](../examples/quickstart/replay.yaml) |
| `bbox_gui` | Feed cards with bounding boxes, detail captures and the recorded trajectory. | [Two synthetic visits](../src/oneuser/assets/bbox_logs/references.jsonl) |
| `multiturn` | Logged steps with visible items and product-page transitions. | [Sample visit](../src/oneuser/assets/multiturn_logs/sample_sessions.jsonl) |

Keep each JSONL file in a single schema. With `dataset: logged`, set
`data_schema` to `bbox_gui` or `multiturn` to select a loader explicitly.
Set `image_root` to the folder that contains the referenced images. When a
session file references `https://` image URLs that have already been mirrored
onto local disk, map each URL prefix to a local directory with
`image_url_mounts` and set `offline_images: true` to block outbound fetches.
Mounted prefixes never expand the remote host allowlist and never fall back to
the network when a local file is missing. Use `image_store_factory` on its
own. Combining it with a mount map or offline mode raises a configuration error.

The bounding-box loader can discard structurally defective sessions. Compare
loaded counts with your source before interpreting a score. Rollout scoring
uses the [bounding-box reference reader](../src/oneuser/evaluation/reference.py).

For the catalog, choose `single_column` or `double_column`. The observation
`modality` can be `text`, `gui` or `multimodal`. In GUI mode the simulator
receives a filtered view and clicks use screen coordinates. Check the current
action specifications before constructing a click.

## Replace one component

The [one-step memory recipe](../examples/recent_memory.yaml) supplies a local
factory. The function in [example_memory.py](../examples/example_memory.py)
constructs a `RecentMemory` with capacity 1. Keep the plugin beside the YAML
file. A module path such as `oneuser.simulator.memory:HierarchicalMemory`
selects an installed class. Loading a plugin executes its module.

| Field | Role in the default modular simulator |
|---|---|
| `profile_factory` | Build profile blocks from a session's user context. |
| `memory_factory` | Reset at the start of a session, read before deciding, write on observation of the result. |
| `codec_factory` | Construct messages and decode the response into a decision. If set, the legacy `policy_factory` takes precedence. |
| `generator_factory` | Produce a reply from the messages. The default `DemoGenerator` works offline. |
| `simulator_factory` | Supply the full [UserSimulator](../src/oneuser/simulator/api.py), replacing the four component factories above. |

These factories take no arguments. A separate `environment_factory` receives
`modality`, `enabled_actions`, `rules` and `max_steps`. The default runner uses
`seed` plus the session index. `max_attempts` bounds the general Rollout loop,
including rejected attempts. The [UserArena entry point](../examples/userarena/training_free/run.py)
has its own protocol and retry budget.

[Compare memory implementations](../examples/README.md) on the same scene
and seed with `python examples/compare_memory.py`.

## Configure a hosted generator

To send multimodal observations to an [OpenAI-compatible
endpoint](../src/oneuser/simulator/generators.py), set these fields in the
run config.

```yaml
modality: multimodal
generator_factory: oneuser.simulator.generators:OpenAIGenerator
```

Set `ONEUSER_LLM_MODEL`, `ONEUSER_OPENAI_BASE_URL` and `ONEUSER_OPENAI_API_KEY`
in the environment. The client falls back to `OPENAI_BASE_URL` and then to
`https://api.openai.com/v1`. Defaults are temperature 0.2, a 512-token
output limit and a 60-second timeout.

The [UserArena baselines](../examples/userarena/training_free/README.md) use
their own model and sampling settings.

## Common problems

| Symptom | Check |
|---|---|
| `Set output_dir in config` | The memory recipe is a component example. Use the comparison script or pass an output directory via the Python API. |
| A file resolves under the wrong folder | Inspect `load_config(path).data_path`. Keep relative paths anchored to the recipe. |
| Replay has no scored steps | Check that the session contains a recorded trajectory. The demo catalog has no logged actions. |
| Evaluation reads Replay when you expected Rollout | Provide `references_path` and the generated `rollout_traces.jsonl`. |
| A training recipe has unknown config fields | Point `training_recipe` at the backend recipe from a OneUser run config. See [Training](training.md). |

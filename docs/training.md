# From a scripted visit to training data

Export five supervised fine-tuning (SFT) examples from the bundled catalog
on CPU after [installation](../README.md). For training-free inference, see
the [UserArena guide](../examples/userarena/training_free/README.md).

## Prepare and inspect a dataset

From the source root, start with a fresh `runs/training-example/`.

```sh
python examples/export_teacher.py runs/training-example/teacher.jsonl
oneuser run examples/training/prepare_sft.yaml
```

The [exporter](../examples/export_teacher.py) uses the first session of the
[GUI scene](../src/oneuser/recipes/roll/scene.yaml). A scripted shopper opens
the Trail Flask, saves it, adds it to the cart, returns to the feed and ends
the visit. Each row stores the messages **before** the action, including the
screen the shopper saw, plus the teacher's response.

The [preparation config](../examples/training/prepare_sft.yaml) reads this
JSONL file and prints the absolute path to the new dataset. Its paths resolve
relative to the YAML file. Inspect the result from the source root.

```sh
python - <<'PY'
import json
from pathlib import Path

data = Path("runs/training-example/dataset")
info = json.loads((data / "dataset_info.json").read_text(encoding="utf-8"))
rows = data / info["oneuser_train"]["file_name"]
for line in rows.read_text(encoding="utf-8").splitlines():
    row = json.loads(line)
    response = json.loads(row["conversations"][-1]["content"])
    print(row["step"], response["action"]["name"], len(row["images"]))
    assert all((data / path).is_file() for path in row["images"])
PY
```

The columns show the step, action and image count.

```text
1 click 1
2 save 1
3 add_to_cart 1
4 back 1
5 end 1
```

- `dataset_info.json` registers `oneuser_train` in ShareGPT format.
- `train.jsonl` preserves the session key, step and system message. The final
  assistant turn contains the original teacher response.
- `images/` stores the image bytes by SHA-256. Each `<image>` in a prompt
  corresponds to the next path in that row's `images` list. The first and
  last turns share a feed image, so five references point to four files.

The exporter requires a new file and the converter requires a new dataset
directory. To repeat both steps, move the previous `runs/training-example/`
aside. If a frame is invalid, inspect the source row in `teacher.jsonl`.
The [reader](../src/oneuser/training/supervision.py) expects inline base64
image URLs. The [converter](../src/oneuser/training/sft.py) reserves
`<image>`, `<video>` and `<audio>` for media blocks and rejects those strings
in plain text or teacher responses. It publishes the dataset only after all
rows pass validation, and also registers `oneuser_val` when separate
`validation_examples` are supplied.

## Paper OPTD

The [minimal OPTD script](../examples/training/optd_minimal.py) runs paired
OPTD in a single process. Point the
[recipe](../examples/training/optd_minimal.yaml) at the STA checkpoint 600
initialization, the paired SFT states (`session_id`, `prompt`, `response`,
`image`), the intent-anchor sidecar and a local image directory, then run:

```sh
oneuser run examples/training/optd.yaml
```

Omit `training_recipe` to use `examples/training/optd_minimal.yaml`.
If its input paths are missing, the CLI lists the fields to configure
and exits before loading the model.

The same script runs directly with
`python examples/training/optd_minimal.py --model ... --data ... --anchors ...
--image-root ... --output-dir ...`; `--help` lists the default settings.
The [launcher](../src/oneuser/training/optd.py) resolves recipe paths relative
to the recipe file and rejects unknown fields.

The 200 rounds are numbered 0 through 199. Each round uses
`42 + step * 1000003` to sample 16 states, first choosing a session
uniformly and then drawing from its reservoir of up to eight states.
The student generates up to 512 tokens at temperature 0.8 from the
prompt and images. The frozen teacher scores the generated response
with and without the intent context.

The teacher length check uses the actual response length. If the combined
length exceeds 32,768 tokens, the state still contributes to supervised
loss. Distillation averages over valid teacher targets, and supervised
loss averages over all sampled states. If no teacher target fits, training
stops before the optimizer update.

The update uses full-vocabulary JSD (β = 0.5), trust-region guidance
(KL budget 0.02) and class-balanced supervised action loss (weight 0.1).
AdamW uses a learning rate of 2e-8 with 10 warmup steps, linear decay and
gradient clipping at 1.0. The student vision tower (`model.visual`) stays
frozen. Checkpoints are saved after rounds 20, 40, …, 180 and 199.
Evaluation uses `checkpoint-120`, after 121 updates.

## Training on a worker

[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) runs SFT with
PyTorch distributed execution or DeepSpeed ZeRO-3. OPD and RL use the
[ROLL framework](https://github.com/alibaba/ROLL) with FSDP2 for training,
vLLM for inference and GEM for the environment.

| Variable | Value checked or used by OneUser |
|---|---|
| `ONEUSER_ROLL_ROOT` | Path to the ROLL source directory on the worker. The recipe can override this path with `roll_root`. |
| `ONEUSER_MODEL_PATH` | Existing model directory on the worker, including `config.json` and the required weights. |
| `ONEUSER_RUN_DIR` | Use a fresh directory for each job. OPD and RL create it at launch. |
| `ONEUSER_RL_STEPS` | Required for RL. OPD also accepts this variable. Minimum 2. |
| `ONEUSER_OPD_STEPS` | Set either step variable for OPD. If both are set, their values must agree. Minimum 2. |

The launcher checks the selected entry before creating the run directory.
RL uses `examples/start_agentic_pipeline.py`. OPD uses
`examples/start_onpolicy_distill_pipeline.py` or the recipe's `launcher` path.
Both paths are relative to the ROLL source directory by default.

Set `mode` and `training_recipe` in the YAML file passed to `oneuser run`.
The recipe configures the backend. The same recipes work with
[LlamaFactoryTrainer](../src/oneuser/training/sft.py) and
[RollTrainer](../src/oneuser/training/roll.py).

| Mode and API | Recipe | Behavior |
|---|---|---|
| `train_sft` / `fit_sft` | [sft.yaml](../src/oneuser/recipes/roll/sft.yaml) | Exports ShareGPT splits, masks prompt tokens and runs `llamafactory.cli train`. |
| `train_opd` / `fit_opd` | [opd.yaml](../src/oneuser/recipes/roll/opd.yaml) | Uses the [ROLL Agentic example](../src/oneuser/recipes/roll/agentic_opd.yaml). See the objective and teacher settings below. |
| `train_rl` / `fit_rl` | [rl.yaml](../src/oneuser/recipes/roll/rl.yaml) | Uses GRPO by default. [TaskGoalReward](../src/oneuser/training/rewards/goal.py) rewards completing the ordered actions on the target item. `val_scene` selects a separate validation scene. The default `eval_steps: 0` disables periodic evaluation. |

The bundled ROLL example computes a sampled-token KL signal. Its teacher
defaults to the student checkpoint unless you set `ONEUSER_TEACHER_MODEL_PATH`.
The launcher sets `ONEUSER_OPD_OBJECTIVE` from `opd_objective`. The example
worker does not use this variable to select a [OneUser loss](../src/oneuser/training/opd/objectives.py).

For the paper's paired training procedure, use [Paper OPTD](#paper-optd).

For example, setting only `ONEUSER_OPD_STEPS=3` passes 3 to the
[Hydra pipeline](../src/oneuser/recipes/roll/agentic_opd.yaml) and selects
`checkpoint-2`. The [launcher](../src/oneuser/training/roll_launcher.py)
rejects conflicting counts before starting ROLL.

## SFT inputs

The 16-GPU recipes for [AlignUSER](../src/oneuser/recipes/sft/alignuser.yaml),
[RecVerse](../src/oneuser/recipes/sft/recverse.yaml) and
[STA](../src/oneuser/recipes/sft/sta.yaml) enable validation. Supply
`validation_examples` separately to `fit_sft` in Python.

RecVerse SFT-600 uses 16 workers, a per-device batch of 1 and 16 accumulation
steps. Each worker runs four preprocessing processes. The vision tower
trains with a 32,768-token cutoff. With the
ten-epoch cosine schedule, evaluation runs every 200 steps. The
[save callback](../src/oneuser/training/recverse_sft.py) stops training after
the first checkpoint at step 600. Setting `max_steps=600` would shorten the
learning-rate schedule. The earlier SFT-2400 run used a frozen vision tower,
a batch of 64 and an 8,192-token cutoff.

Pass the same ordered splits and recipe to every platform rank. In a
shared run directory the first rank publishes the dataset and YAML once.
Other ranks wait up to 30 minutes for publication, then check the process
group, configuration, samples and exported files before launching. The
filesystem must support atomic rename and advisory `flock` locks across
workers. With separate run directories, each worker prepares its own copy.
Use a new directory after a failed job. Only rank zero returns a manifest.

The `train_sft` CLI accepts a single training file. For the smaller SFT
recipe, save this config in the source root and use the teacher JSONL from
the CPU example. Keep the same dataset name and revision.

```yaml
mode: train_sft
dataset: catalog
dataset_revision: "1"
samples_path: runs/training-example/teacher.jsonl
training_recipe: src/oneuser/recipes/roll/sft.yaml
```

## Choose an RL algorithm

The recipe's `algorithm` selects the Hydra pipeline. The same scene and
`reward_factory` can be used across algorithms. The [launcher](../src/oneuser/training/roll_launcher.py)
maps `ppo` to `gae` and validates the estimator of a custom pipeline. PPO
also needs a critic, which adds model and optimizer memory.

| Recipe | ROLL settings |
|---|---|
| [GRPO](../src/oneuser/recipes/roll/rl.yaml) | Eight trajectories per initial state. Normalize rewards within each trajectory group. |
| [PPO](../src/oneuser/recipes/roll/rl_ppo.yaml) | Eight groups of one, batch normalization and an FSDP2 critic on the actor training devices. |
| [REINFORCE](../src/oneuser/recipes/roll/rl_reinforce.yaml) | Identity reward normalization. |
| [REINFORCE++](../src/oneuser/recipes/roll/rl_reinforce_plus_plus.yaml) | Batch mean and standard deviation, actor KL loss with coefficient 0.001. |
| [GiGPO](../src/oneuser/recipes/roll/rl_gigpo.yaml) | One training row per action, trajectory and state groups, step discount 0.95. Longer visits produce more rows. |

When a prompt reaches `sequence_length` before generation, the
[environment manager](../src/oneuser/training/roll_manager.py) applies the
terminal reward and metrics once to the last generated action. The pending
prompt adds no training tokens. If the first prompt already reaches the
limit, the manager raises an error before creating a sample.

## Verify a completed job

For SFT, OPD and RL, `oneuser.json` records the backend, recipe and checkpoint path.

| Mode | Expected checkpoint |
|---|---|
| SFT | `model/checkpoint-<final_step>` from `max_steps` or `expected_final_step` |
| OPD and RL | `checkpoints/checkpoint-<steps minus one>` |

For full-model SFT and ROLL actor or student exports, OneUser checks for a nonempty `model.safetensors` or
`pytorch_model.bin` in the checkpoint directory. Sharded models require the
matching `.index.json` and all numbered shards. An optimizer state alone
fails this check.

OPD and RL also accept a single timestamped checkpoint at that step.
The model files must be at the checkpoint root. Verify the checkpoint by loading it on the worker.

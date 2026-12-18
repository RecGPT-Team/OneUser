# UserArena Replay and Rollout

Use the same [inference and scoring entry point](run.py) for six policies on
public UserArena sessions. Model inference runs on a GPU. Scoring and
the scripted integration tests run on CPU.

| Policy | Input and language | History |
|---|---|---|
| [RecAgent](methods/recagent/policy.py) | English text | Three-tier memory and FAISS |
| [A/B Agent](methods/abagent/policy.py) | Screenshots and English instructions | OPeRA tools and pre-session click and purchase history |
| [STA (SFT-600)](sta.py) | Current screenshot and Chinese instructions | Profile and up to ten text steps |
| [OPTD](sta.py) | Same inputs as STA with the selected OPTD checkpoint | Profile and up to ten text steps |
| [RecVerse (SFT-600)](recverse_eval.py) | GUI screenshots and English instructions | Working, episodic and preference memory |
| [AlignUSER](alignuser.py) | Chinese page text and instructions | Profile and up to ten text steps |

Product titles, reviews and image text retain their original languages.

## 1. Install and check the public data

Use Python 3.10+ and run the following commands from the OneUser root.
The CPU tests use scripted actions and synthetic examples with the public UserArena release.
See the [UserArena license](https://github.com/RecGPT-Team/UserArena/blob/d37e3c062d30950f2a3744c66a18fda9aa72c1f7/LICENSE).

```bash
python -m pip install -e .
git clone https://github.com/RecGPT-Team/UserArena.git public-userarena
git -C public-userarena checkout --detach d37e3c062d30950f2a3744c66a18fda9aa72c1f7
USERARENA_PUBLIC=public-userarena python -m unittest discover -s tests -p 'test_training_free*.py'
```

The [entry point](run.py) reads `data/sessions.jsonl` and imports the simulator
and evaluation modules from the UserArena checkout. Replay uses
the image CDN to read detail-page dimensions for scrolling, including in
text mode.

## 2. Prepare the inference host

vLLM loads local models with `trust_remote_code=True`.

### RecAgent and A/B Agent setup

Use complete snapshots of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) and [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130) on the inference host. The runner loads existing directories offline.

The reference runs used one A100 per method with the host's Torch 2.10.0 and [vLLM build](https://github.com/vllm-project/vllm/commit/3bbb2046ff320395c80c139e55e7c1947c3fb5e1). Use a compatible CUDA image with Qwen3.5 support. Install the supporting packages in that image, preserving its Torch and vLLM pair. The observed versions were Transformers 5.2.0, sentence-transformers 6.3.0, faiss-cpu 1.16.1, OpenAI SDK 2.44.0 and Pillow 10.4.0.

| Setting | RecAgent | A/B Agent |
|---|---|---|
| Context / maximum output per call | 32,768 / 512 tokens | 32,768 / 512 tokens |
| Temperature / top-p / top-k | 0.7 / 0.9 / 0 | 0.7 / 0.6 / −1 |
| Seed settings | Memory 42 | vLLM engine 42 |

Both policies disable thinking and leave the per-request sampling seed unset.
The [RecAgent backend](methods/recagent/backend.py) uses top-p 0.9.
Sampling and memory timing can affect the scores.

### STA, OPTD and RecVerse setup

Use a local Hugging Face checkpoint directory
with the tokenizer, chat template and image processor. For OPTD, use
`checkpoint-120` from the [training run](../../../docs/training.md#paper-optd). These policies use vLLM, Torch and Transformers with
multimodal support and the public UserArena simulator and evaluation modules.

For RecVerse use the [SFT-600 checkpoint](../../../docs/training.md)
with its processor configuration. The [RecVerse agent](methods/recverse/agent.py)
is included under the [MIT license](../../../THIRD_PARTY.md#mit-license).

### AlignUSER setup

Use a local [AlignUSER checkpoint](../../../docs/training.md#sft-inputs)
with its tokenizer and chat template. Install vLLM and Transformers with
Qwen3.5 support. The policy sends a single text message per step.

## 3. Generate and score

### RecAgent and A/B Agent

Both policies use English detail-page descriptions.

Only A/B Agent inference needs a separate local copy of
[ABAgent](https://github.com/Applied-Machine-Learning-Lab/ABAgent). Set
`USERARENA_ABAGENT_ROOT` to its root directory containing `autosim/agent.py`,
`autosim/base.py` and `autosim/tools/base.py`. The [loader](methods/abagent/source.py)
uses these modules with the shopping [decision flow](methods/abagent/opera.py),
[history](methods/abagent/history.py) and [page observations](methods/abagent/observation.py).

Set the two model paths and choose a new output directory for each run.

```bash
export USERARENA_ABAGENT_ROOT=/path/to/ABAgent
export MODEL=/path/to/Qwen3.5-2B
export EMBEDDING=/path/to/all-mpnet-base-v2
for method in recagent abagent; do
  for phase in replay rollout; do
    out="../userarena-runs/$method/$phase"
    python -m examples.userarena.training_free.run infer \
      --userarena public-userarena --method "$method" --phase "$phase" \
      --model "$MODEL" --embedding "$EMBEDDING" --output "$out/raw" || exit 1
    python -m examples.userarena.training_free.run score \
      --userarena public-userarena --method "$method" --phase "$phase" \
      --input "$out/raw" --output "$out/scores" || exit 1
  done
done
```

### STA, OPTD and RecVerse

Set the model paths on the inference host. Keep a separate output directory
for each checkpoint.

```bash
export STA_MODEL=/path/to/sta-sft600
export OPTD_MODEL=/path/to/optd-minimal/checkpoint-120
export RECVERSE_MODEL=/path/to/recverse-sft600
for method in sta-sft600 optd recverse; do
  case "$method" in
    sta-sft600) model="$STA_MODEL" ;;
    optd) model="$OPTD_MODEL" ;;
    recverse) model="$RECVERSE_MODEL" ;;
  esac
  for phase in replay rollout; do
    out="../userarena-runs/$method/$phase"
    python -m examples.userarena.training_free.run infer \
      --userarena public-userarena --method "$method" --phase "$phase" \
      --model "$model" --output "$out/raw" || exit 1
    python -m examples.userarena.training_free.run score \
      --userarena public-userarena --method "$method" --phase "$phase" \
      --input "$out/raw" --output "$out/scores" || exit 1
  done
done
```

#### STA and OPTD inputs

[Page text](methods/sta/views.py) and [prompts](methods/sta/context.py) use
the checkpoint's Chinese instructions. Each request supplies one current RGB
image at a processor budget of 200,704 pixels and up to ten preceding actions
as text. The context limit is 32,768 tokens including 512 reserved for output.

| Phase | Sampling | Screenshot and history |
|---|---|---|
| Replay | Temperature 0, top-p 1, stop at `<\|im_end\|>` or `<\|endoftext\|>` | Use the logged frame. Render a missing Feed frame and stop the session on a missing detail frame. Commit the human action to history. |
| Rollout | Temperature 1, top-p 0.95, engine seed 42 | Render the live page. Keep only executed actions and their rationales in the next prompt. Disable thinking in the checkpoint chat template. |

#### RecVerse inputs

The [GUI adapter](methods/recverse/simulator.py) renders the current page and
includes up to three previous screenshots. It maps click coordinates on a
0–1000 scale to screen pixels and resolves the target against the feed layout.
Replay commits the logged action. Rollout updates memory only after execution.

Each image uses a budget of 200,704 pixels. Each call reserves 512 of 32,768
tokens for generation with thinking disabled. Replay uses greedy decoding
with the same stop tokens as STA. Rollout uses temperature 1, top-p 0.95 and
engine seed 42 with the model's default stop tokens.

### AlignUSER

Match the method label to the checkpoint directory. The example uses
`alignuser-sft2400`. The other labels are `alignuser-sft600`,
`alignuser-sft1600` and `alignuser-sft2270`.

```bash
method=alignuser-sft2400
model=/path/to/alignuser-sft2400
for phase in replay rollout; do
  out="../userarena-runs/$method/$phase"
  python -m examples.userarena.training_free.run infer \
    --userarena public-userarena --method "$method" --phase "$phase" \
    --model "$model" --output "$out/raw" || exit 1
  python -m examples.userarena.training_free.run score \
    --userarena public-userarena --method "$method" --phase "$phase" \
    --input "$out/raw" --output "$out/scores" || exit 1
done
```

Both phases use engine seed 42 and disable thinking. Each call reserves
512 of 32,768 tokens for output. The prompt includes the profile, recent
purchase and click titles, and up to ten prior steps.

- Replay uses temperature 0 and top-p 1. It removes media actions from
  the instructions and candidates, deduplicates visible titles and records
  the logged action with an empty rationale.
- Rollout uses temperature 1 and top-p 0.95. It keeps the full instructions
  and the current page's action mask. Only executed actions and their
  rationales enter history. Rejected attempts remain in the trace.

### Rescore or resume

To rescore a run, pass its `raw` directory to `score --input` with a new
output directory. To resume RecAgent Replay, use the same checkout and models.

```bash
python -m examples.userarena.training_free.run infer \
  --method recagent --phase replay --userarena public-userarena \
  --model "$MODEL" --embedding "$EMBEDDING" \
  --resume-from ../userarena-runs/recagent/replay/raw --output ../userarena-runs/recagent/replay/resumed
```

Pass the resumed directory to `score --input`. Recovery checks source
hashes, model identity and checkpoint order. It retains recorded failures
and restarts the first incomplete session.

## 4. Inspect a run

Check session and action coverage in `scores/coverage.json` before reading
`scores/headline.json` and `scores/report.json`. The runner records model
settings in `raw/model.json` and runtime versions in `raw/run.json`.

Replay includes missing predictions in its denominators. Rollout includes
failed and empty episodes. An episode stops after at most 31 executed steps
or three consecutive invalid attempts.

STA and OPTD use the [AlignUSER parser and history updates](alignuser.py)
during Rollout. The prompt keeps the full action descriptions and lists the
actions available on the current page. Rejected attempts remain in the trace.
The [native trace converter](methods/traces.py) uses the recorded action,
parser flags and environment rejection reason for scoring.

See the [metric definitions](../../../docs/evaluation.md).

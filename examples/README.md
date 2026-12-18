# OneUser examples

Use Python 3.10+ and run `python -m pip install -e .` from the source root.
All commands below assume that directory. The local examples work offline
after installation and use the [bundled fixtures](../src/oneuser/assets).

| Goal | Start here | What to look for |
|---|---|---|
| Inspect a logged visit | `python examples/logged_session.py` | The first observation is a feed and the first Replay step has index 0. |
| Compare a prediction to a recorded action | [Replay and Rollout](quickstart/README.md) | Score the generated traces with the provided YAML files. |
| Change one simulator component | `python examples/compare_memory.py` | Compare how the generator uses the previous actions. |
| Prepare multimodal training examples | [Export and prepare SFT data](../docs/training.md) | Inspect the generated records and referenced images before training. |

## Try the memory example

```sh
python examples/compare_memory.py
```

The [script](compare_memory.py) reads [recent_memory.yaml](recent_memory.yaml)
and replaces only `memory_factory`. The local [plugin](example_memory.py) retains
one action. Compare its history with
[HierarchicalMemory](../src/oneuser/simulator/memory/hierarchical.py)
when the shopper saves an item and then adds it to the cart.

The [demo generator](../src/oneuser/simulator/generators.py) follows the
same script in both runs.

To keep the two runs, specify a new directory.

```sh
python examples/compare_memory.py --output runs/memory
```

Inspect `recent/run.json` and `hierarchical/run.json` under that directory.
Compare `recipe.memory_factory` and `component_sha256`, then open each
`rollout_traces.jsonl`. Without `--output` the script cleans up after itself.

## Paper OPTD

The [OPTD example](training/optd.yaml) runs the
[minimal training script](training/optd_minimal.py) with the
[default recipe](training/optd_minimal.yaml); see the
[training guide](../docs/training.md#paper-optd).

## External benchmarks

[RecAgent, A/B Agent, STA, OPTD, RecVerse and AlignUSER](userarena/training_free/README.md) use the
UserArena checkout specified in the evaluation guide. Run the integration
tests on CPU and inference on a GPU with the specified model snapshots.

[Configuration and plugins](../docs/configuration.md) · [Metrics](../docs/evaluation.md) · [Tests](../tests/README.md)

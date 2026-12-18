# OneUser documentation

Start with the [offline walkthrough](../examples/quickstart/README.md).
Compare how Replay and Rollout advance from the same observation.

```mermaid
flowchart LR
    session["Logged feed"] --> obs["Pre-action observation"]
    obs --> decision["Simulator predicts an action"]
    decision --> replay["Replay records prediction"]
    decision --> rollout["Rollout executes prediction"]
    replay --> feed["Advance with logged action"]
    rollout --> detail["Advance with executed action"]
    feed --> score1["Replay metrics"]
    detail --> score2["Rollout metrics"]
    session -->|reference| score2
```

## Interfaces

| I want to… | Read | Code to inspect |
|---|---|---|
| Build a visit one action at a time | [Python API](python-api.md) | [Environment](../src/oneuser/environment/interactive.py), [shared types](../src/oneuser/types.py) |
| Load a catalog or recorded session | [Configuration](configuration.md) | [Dataset loaders](../src/oneuser/datasets), [config loader](../src/oneuser/config.py) |
| Try another memory or simulator | [Component factories](configuration.md) | [Memory comparison](../examples/compare_memory.py), [protocols](../src/oneuser/simulator/api.py) |
| Score saved predictions and explain a number | [Evaluation](evaluation.md) | [Evaluator](../src/oneuser/evaluation/evaluator.py), [metric definitions](../src/oneuser/evaluation/metrics) |
| Prepare supervised data or choose a training recipe | [Training](training.md) | [Exporter](../examples/export_teacher.py), [SFT recipes](../src/oneuser/recipes/sft), [ROLL recipes](../src/oneuser/recipes/roll) |
| Run UserArena Replay and Rollout | [UserArena guide](../examples/userarena/training_free/README.md) | [Native entry point](../examples/userarena/training_free/run.py) |

## Project files

The Python package includes the catalog, sample sessions and training
recipes. Run the examples and tests from the source checkout. The YAML
recipes resolve data paths relative to the file that defines them.

Each run writes its manifest and traces to a new directory.

[Examples index](../examples/README.md) · [Running tests](../tests/README.md) · [Project overview](../README.md)

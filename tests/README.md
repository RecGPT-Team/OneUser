# Test OneUser

From the source root, use Python 3.10+ in a virtual environment. The default
suite uses `unittest` with synthetic fixtures, scripted generators and mock
transports. It runs on CPU with the package dependencies.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

Leave `USERARENA_PUBLIC` and `ONEUSER_ROLL_ROOT` unset for the local suite.
Test discovery includes the [Python walkthrough](../docs/python-api.md).
CLI tests use temporary directories.

## Run a focused suite

```sh
python -m unittest discover -s tests -p 'test_quickstart.py' -v
python -m unittest discover -s tests -p 'test_replay_contracts.py' -v
python -m unittest discover -s tests -p 'test_training_examples.py' -v
```

Change the pattern to any filename below.

| If you change… | Check |
|---|---|
| Commands or examples | [Four CLI recipes](test_quickstart.py), [memory comparison and API guide](test_examples.py) |
| Configs and Python plugins | [Relative paths, module isolation and component hashes](test_config.py) |
| Environment or simulator | [State transitions and rendering](test_environment.py), [messages and memory](test_simulator.py) |
| Replay or evaluation | [Cursor sequencing, teacher history and wrong targets](test_replay_contracts.py), [trace and metric checks](test_evaluation.py) |
| Training | [SFT data preparation](test_training_examples.py), [LLaMA-Factory SFT recipes](test_alignuser_sft.py), [objectives](test_training.py), [launcher contracts](test_roll.py), [upstream integration](test_roll_native.py) |
| UserArena policies | [Checkpoint integrity and recovery](test_training_free_resume.py), [native interface](test_training_free_native.py) |

## Optional dependencies

| Requirement | What it enables |
|---|---|
| PyTorch | OPTD sampling, prompt, loss and adapter tests. The tiny model test also requires Transformers. |
| `hydra-core` | Composition and validation of the bundled RL configurations. |
| ROLL's GEM package and Hydra | Constructing the OneUser environment from the composed configuration. |
| `ONEUSER_ROLL_ROOT` pointing to the [ROLL source directory](../docs/training.md#training-on-a-worker) with its dependencies installed | Exercising the upstream entry point and advantage operators on CPU with model and cluster services replaced. |
| `USERARENA_PUBLIC` pointing to the [specified public checkout](../examples/userarena/training_free/README.md) | Loading the public simulator and evaluator for scripted tests with synthetic observations. |

Run the baseline tests against the checkout in `public-userarena/`.

```sh
USERARENA_PUBLIC=public-userarena python -m unittest discover -s tests -p 'test_training_free*.py' -v
```

Verbose output lists the reason for each skipped test. A missing optional
dependency skips the corresponding tests.

## Adding a regression test

Choose a small fixture and assert an observable result.
For example, [test_quickstart.py](test_quickstart.py) generates its traces
in a temporary directory before scoring them.

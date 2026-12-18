# OneUser

OneUser simulates how a shopper browses a feed, opens a product and decides
whether to buy. **Replay** asks whether the simulator predicts the next
recorded action. **Rollout** lets it act and measures how the resulting visits
compare with the recorded ones.

[![A shopper and the OneUser agent choose the same cart for different reasons. Watch the 30-second demo.](assets/oneuser-launch.jpg)](assets/oneuser-launch.mp4)

[▶ Watch the 30-second demo](assets/oneuser-launch.mp4) · [Documentation](docs/README.md) · [Examples](examples/README.md) · [Tests](tests/README.md) · [UserArena reproduction](examples/userarena/training_free/README.md)

## Run a local experiment

Use Python 3.10+ in a virtual environment. Run these commands from the
project root. The example uses a scripted shopper and runs offline on CPU.

```sh
python -m pip install -e .
python examples/compare_memory.py
```

Compare how the shopper uses recent actions and longer-term memory.

The [example](examples/compare_memory.py) changes one factory in the
[configuration](examples/recent_memory.yaml). Run `oneuser demo` to try the
same catalog in a browser at [localhost](http://127.0.0.1:8765).

## Generate and score traces

Compare Replay and Rollout on two sample visits with six recorded actions.

```sh
oneuser run examples/quickstart/replay.yaml
oneuser run examples/quickstart/rollout.yaml
oneuser run examples/quickstart/score_replay.yaml
oneuser run examples/quickstart/score_rollout.yaml
```

[Inspect the generated traces](examples/quickstart/README.md) to compare
the simulator's choices with the recorded actions.
The [evaluation guide](docs/evaluation.md) explains the ten metrics,
their denominators and missing values.

## Choose your next step

| Goal | Guide |
|---|---|
| Step through a visit in Python | [Environment and Replay cursor](docs/python-api.md) |
| Bring a session file or replace a component | [Configuration and plugins](docs/configuration.md) |
| Turn a GUI visit into supervised examples | [CPU data preparation, LLaMA-Factory SFT and ROLL training](docs/training.md) |
| Run RecVerse or another UserArena policy | [Replay and Rollout](examples/userarena/training_free/README.md) |
| Verify a change before contributing | [Test suites and optional dependencies](tests/README.md) |


## License

The [MIT license](LICENSE) covers original OneUser contributions.
See [third-party notices](THIRD_PARTY.md) for adapted code and external data.

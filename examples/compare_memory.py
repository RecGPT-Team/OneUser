"""Compare two memory operators on the same synthetic catalog visit."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oneuser import load_config, run_rollout


def compare(output: Path) -> None:
    base = load_config(Path(__file__).with_name("recent_memory.yaml"))
    memories = {
        "recent": base.memory_factory,
        "hierarchical": "oneuser.simulator.memory:HierarchicalMemory",
    }
    for name, factory in memories.items():
        config = replace(base, memory_factory=factory)
        run = run_rollout(config, output_dir=output / name)
        manifest = json.loads(run.manifest.read_text(encoding="utf-8"))
        episode = json.loads(run.canonical_traces.read_text(encoding="utf-8"))
        actions = [step["action"] for step in episode["steps"] if step["executed"]]
        print(f"{name} ({manifest['status']}, {manifest['attempts']} attempts)")
        print("  " + " -> ".join(actions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Keep traces in a new directory")
    args = parser.parse_args()
    if args.output is None:
        with TemporaryDirectory() as tmp:
            compare(Path(tmp))
    else:
        try:
            args.output.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Choose a new output directory. {args.output} already exists.")
        compare(args.output)


if __name__ == "__main__":
    main()

"""Minimal declarative CLI: `oneuser run <config.yaml>` and `oneuser demo`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .demo import server
from .runtime import run_from_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="oneuser",
        description="OneUser: modular user simulation, evaluation, and training framework.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run_cmd = commands.add_parser(
        "run",
        help="Execute a declarative YAML configuration (rollout, replay, evaluation or training)",
    )
    run_cmd.add_argument("config", type=Path, help="Path to declarative YAML config")

    demo_cmd = commands.add_parser(
        "demo",
        help="Launch the interactive local browser demo",
    )
    demo_cmd.add_argument("--host", default="127.0.0.1")
    demo_cmd.add_argument("--port", default=8765, type=int)

    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "run":
        result = run_from_config(args.config)
        if result is not None:
            print(result)
        return
    if args.command == "demo":
        with server(args.host, args.port) as httpd:
            print(f"OneUser demo: http://{args.host}:{httpd.server_port}", flush=True)
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()

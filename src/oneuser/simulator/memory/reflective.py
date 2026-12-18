from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, Optional

from oneuser.plugins import standalone_module
from oneuser.types import Block


class ReflectiveMemory:
    """Adapt a store with ``recent()`` and timestamped ``add_observation()`` calls."""

    def __init__(
        self,
        store_factory: Callable[[Any], Any],
        *,
        recent: int = 5,
        source_path: Optional[Path | str] = None,
        expected_revision: Optional[str] = None,
    ) -> None:
        location = source_path or os.environ.get("ONEUSER_REFLECTIVE_STORE_PATH")
        if not location:
            raise ValueError("Supply source_path or set ONEUSER_REFLECTIVE_STORE_PATH")
        resolved = Path(location).resolve()
        if expected_revision is not None:
            repo_dir = resolved if resolved.is_dir() else resolved.parent
            version = subprocess.run(
                ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if version != expected_revision:
                raise ValueError(f"Unexpected plugin checkout revision at {repo_dir}: {version}")
        self.module = standalone_module("_oneuser_reflective_memory", resolved)
        self.store_factory = store_factory
        self.recent = recent
        self.reset()

    def reset(self) -> None:
        self.store = self.store_factory(self.module)

    def read(self, observation):
        del observation
        value = self.store.recent(self.recent)
        return (Block("text", value),) if value else ()

    def write(self, before, decision, result) -> None:
        del before
        data = decision.memory_write
        if result.executed is None or not data or "observation" not in data:
            return
        if not isinstance(data["observation"], str) or not isinstance(
            data.get("timestamp"), str
        ):
            raise ValueError(
                "ReflectiveMemory requires an explicit observation string and ISO timestamp"
            )
        self.store.add_observation(
            data["observation"], now=datetime.fromisoformat(data["timestamp"])
        )

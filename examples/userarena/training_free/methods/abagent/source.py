from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Type


@dataclass(frozen=True)
class ABAgentSource:
    root: Path
    Action: Type
    Tool: Type
    Agent: Type
    LongTermMemory: Type
    WorkingMemory: Type


SOURCE_FILES = ("autosim/agent.py", "autosim/base.py", "autosim/tools/base.py")
_CACHE: dict[Path, ABAgentSource] = {}


class SourceConflictError(RuntimeError):
    pass


class _UnconfiguredLLM:
    def __init__(self, llm_configs=None):
        self.configs = dict(llm_configs or {})

    def create(self, *args, **kwargs):
        raise RuntimeError("ABAgent LLM proxy was not configured")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load {} from {}".format(name, path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _utils_module() -> types.ModuleType:
    module = types.ModuleType("autosim.utils")
    pattern = r"```[ \t]*(\w+)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```"

    def extract_code(text: str, pattern: str = pattern, detect_single_line_code: bool = False):
        if not detect_single_line_code:
            matches = re.findall(pattern, text, flags=re.DOTALL)
            return matches if matches else [("unknown", text)]
        code_pattern = re.compile(pattern + r"|`([^`]+)`")
        extracted = []
        for language, block, inline in code_pattern.findall(text):
            if block:
                extracted.append((language.strip(), block.strip()))
            elif inline:
                extracted.append(("", inline.strip()))
        return extracted

    module.extract_code = extract_code
    module.pretty_print_message = lambda message: None
    return module


def load_abagent_source(source_root=None) -> ABAgentSource:
    source_root = source_root or os.environ.get("USERARENA_ABAGENT_ROOT")
    if not source_root:
        raise ValueError("Set USERARENA_ABAGENT_ROOT to the ABAgent directory containing autosim/")
    root = Path(source_root).expanduser().resolve()
    autosim_root = root / "autosim"
    missing = [name for name in SOURCE_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Invalid ABAgent directory {root}, missing {', '.join(missing)}")
    if root in _CACHE:
        return _CACHE[root]

    existing = sys.modules.get("autosim")
    if existing is not None:
        existing_root = getattr(existing, "__oneuser_abagent_root__", None)
        if existing_root != str(root):
            raise SourceConflictError(
                "an incompatible autosim package is already loaded; start a clean process"
            )

    package = existing or types.ModuleType("autosim")
    package.__path__ = [str(autosim_root)]
    package.__package__ = "autosim"
    package.__oneuser_abagent_root__ = str(root)
    sys.modules["autosim"] = package

    base = _load("autosim.base", autosim_root / "base.py")
    tools_base = _load("autosim.tools.base", autosim_root / "tools" / "base.py")
    tools = types.ModuleType("autosim.tools")
    tools.__path__ = [str(autosim_root / "tools")]
    tools.Tool = tools_base.Tool
    sys.modules["autosim.tools"] = tools

    llms = types.ModuleType("autosim.llms")
    llms.OpenAILLM = _UnconfiguredLLM
    sys.modules["autosim.llms"] = llms
    sys.modules["autosim.utils"] = _utils_module()

    agent = _load("autosim.agent", autosim_root / "agent.py")
    bundle = ABAgentSource(
        root=root,
        Action=base.Action,
        Tool=tools_base.Tool,
        Agent=agent.Agent,
        LongTermMemory=agent.LongTermMemory,
        WorkingMemory=agent.WorkingMemory,
    )
    _CACHE[root] = bundle
    return bundle

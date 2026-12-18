"""Run or rescore the original policies in OneUser on the UserArena release."""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import ssl
import sys

from .checkpoints import PROTOCOL, atomic, run_sessions

ROOT = Path(__file__).resolve().parent
STA_METHODS = {"sta-sft600": "STA (SFT-600)", "optd": "OPTD"}
ALIGNUSER_METHODS = {
    f"alignuser-sft{step}": f"AlignUSER (SFT-{step})" for step in (600, 1600, 2270, 2400)
}
LABELS = {
    "recagent": "RecAgent", "abagent": "ABAgent", "recverse": "RecVerse",
    **STA_METHODS, **ALIGNUSER_METHODS,
}


def file_digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_release(repo):
    data = repo / "data/sessions.jsonl"
    if not data.is_file():
        raise FileNotFoundError(f"Missing UserArena sessions file: {data}")
    sys.path[:0] = [str(repo.resolve()), str(ROOT / "methods")]
    import simulator
    from evaluation import trace
    if not all(Path(m.__file__).resolve().is_relative_to(repo.resolve()) for m in (simulator, trace)):
        raise ImportError("simulator/evaluation must come from the specified public release")
    trust = ssl.get_default_verify_paths()
    if not (trust.cafile or trust.capath or "SSL_CERT_FILE" in os.environ or "SSL_CERT_DIR" in os.environ):
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    return data


def snapshot_files(directory):
    return {str(f.relative_to(directory)): file_digest(f) for f in sorted(directory.rglob("*"))
            if f.is_file() and not any(p.startswith(".") for p in f.relative_to(directory).parts)}


def sessions(data, store):
    from examples.userarena.training_free.pages import Session
    for raw in rows(data):
        yield Session(raw, store)


def new_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose an empty output directory: {path}")


def policy_for(args, data, store):
    if args.method in ALIGNUSER_METHODS:
        from .alignuser import policy_for_phase
        return policy_for_phase(args.model, args.phase)
    if args.method == "recverse":
        from .recverse_eval import policy_for_phase
        return policy_for_phase(args.model, args.phase)
    if args.method in STA_METHODS:
        from .sta import policy_for_phase
        return policy_for_phase(args.model, args.phase)
    from recagent.memory import MemoryConfig, SentenceTransformerEmbedder
    from recagent.policy import RecAgentPolicy
    from recagent.backend import OfflineVLLMBackend

    if not args.model.is_dir() or not args.embedding.is_dir():
        raise ValueError("Provide the existing base and embedding model directories on the inference host")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.method == "recagent":
        backend = OfflineVLLMBackend(str(args.model), temperature=0.7, max_tokens=512,
                                     max_model_len=32768, gpu_memory_utilization=0.8)
        return RecAgentPolicy(backend, MemoryConfig(embedding_model=str(args.embedding),
                                                    seed=42, embedding_device="cpu"))
    from types import SimpleNamespace
    from abagent.backend import MultimodalVLLMBackend
    from abagent.history import activity_limits
    from abagent.images import Screenshots
    from abagent.policy import ABAgentPolicy
    limits = activity_limits(sessions(data, store))
    embedder = SentenceTransformerEmbedder(str(args.embedding), device="cpu")
    backend = MultimodalVLLMBackend(SimpleNamespace(model_path=str(args.model),
        temperature=0.7, max_tokens=512, top_p=0.6, top_k=-1, enable_thinking=False,
        seed=42, max_model_len=32768, gpu_memory_utilization=0.8))
    return ABAgentPolicy(backend, screenshots=Screenshots(), embedder=embedder,
                         activity_limits=limits)


def run_native(args, data, store, policy):
    from runners import run_evaluation, run_replay_evaluation, reject_total_inference_failure
    cohort = [s for s in sessions(data, store) if s.simple_rollout_ready]
    ids = [s.session_id for s in cohort]
    if len(ids) != 535 or len(set(ids)) != 535 or not all(ids):
        raise ValueError("Expected 535 distinct eligible public sessions")
    from runners import aggregate_replay_session_records, aggregate_session_records

    def run_one(session, destination):
        if args.phase == "replay":
            run_replay_evaluation(policy, [session], destination, max_steps=200,
                                  item_ranker="none", respect_agent_stop=False)
        else:
            run_evaluation(policy, [session], destination, max_steps=31,
                           max_invalid_retries=3, aligned_rollout=True)

    aggregate = aggregate_replay_session_records if args.phase == "replay" else aggregate_session_records
    receipt = run_sessions(args.output, args.phase, cohort, run_one, aggregate, args.resume_from)
    reject_total_inference_failure(args.output)
    prefix = "replay" if args.phase == "replay" else "eval"
    write_json(args.output / "completed.json", {
        "sessions": ids, "phase": args.phase, "method": args.method, "protocol": PROTOCOL,
        "sha256": {name: file_digest(args.output / name)
                   for name in (prefix + "_outputs.jsonl", prefix + "_sessions.jsonl")}, **receipt,
    })


def score(args, data, store):
    from oneuser.evaluation.evaluator import Evaluator
    from traces import sim_traces, replay_steps
    completed = json.loads((args.input / "completed.json").read_text())
    if completed["method"] != args.method or completed["phase"] != args.phase:
        raise ValueError("Method or phase differs from the recorded run")
    if completed.get("protocol") != PROTOCOL:
        raise ValueError("Expected native OneUser predictions. Legacy runs have a different state set.")
    ids = completed["sessions"]
    if len(ids) != 535 or len(set(ids)) != 535:
        raise ValueError("Incomplete or duplicate session manifest")
    trace_path = args.output / ("simulator.jsonl" if args.phase == "rollout" else "traces.jsonl")
    counts = dict(sessions=0, emitted=0, predictions=0, clicks=0, errors=0)
    prefix = "replay" if args.phase == "replay" else "eval"
    status_file = args.input / f"{prefix}_sessions.jsonl"
    output_file = args.input / f"{prefix}_outputs.jsonl"
    for path in (status_file, output_file):
        if file_digest(path) != completed["sha256"][path.name]:
            raise ValueError(f"Evidence hash mismatch for {path.name}")
    records = list(rows(status_file))
    if [r["session_id"] for r in records] != ids:
        raise ValueError("Native session statuses differ from the completed cohort")
    counts["errors"] = sum(bool(r.get("error")) for r in records)
    with trace_path.open("x") as trace:
        if args.phase == "rollout":
            from traces import load_episode_status
            catalogue = {s.session_id: s for s in sessions(data, store)}
            if list(catalogue) != ids:
                raise ValueError("Rollout cohort order differs from the public release")
            normalized = sim_traces(output_file, sessions=catalogue, model=LABELS[args.method],
                                    episode_status=load_episode_status(status_file))
            if {s.session_id for s in normalized} != set(ids):
                raise ValueError("Missing or unexpected rollout session")
            for episode in normalized:
                trace.write(json.dumps(episode.to_dict(), ensure_ascii=False) + "\n")
            counts["sessions"] = counts["emitted"] = len(normalized)
            counts["predictions"] = sum(len(t.steps) for t in normalized)
            del normalized, catalogue
        else:
            from itertools import groupby
            groups = iter(groupby(rows(output_file), key=lambda row: row["session_id"]))
            current = next(groups, None)
            for i, session in enumerate(sessions(data, store)):
                if ids[i] != session.session_id:
                    raise ValueError("Replay cohort order differs from the public release")
                emitted = current is not None and current[0] == session.session_id
                payloads = current[1] if emitted else ()
                for step in replay_steps(session, payloads):
                    counts["predictions"] += step.prediction_present
                    counts["clicks"] += step.gt_action == "click"
                    counts["emitted"] += 1
                    trace.write(json.dumps(dict(step.to_dict(), model=LABELS[args.method]),
                                           ensure_ascii=False) + "\n")
                if emitted:
                    current = next(groups, None)
                counts["sessions"] += 1
            if current is not None:
                raise ValueError("Unmatched native replay outputs")
    expected = 535 if args.phase == "rollout" else 7907
    if counts["sessions"] != 535 or counts["emitted"] != expected or (args.phase == "replay" and counts["clicks"] != 735):
        raise ValueError(f"Public cohort denominator mismatch: {counts}")
    evaluator = Evaluator()
    if args.phase == "replay":
        evaluator.score_replay(trace_path, output_dir=args.output)
    else:
        evaluator.score_rollout(trace_path, data, output_dir=args.output, model_label=LABELS[args.method])
        trace_path = args.output / "traces.jsonl"
    write_json(args.output / "coverage.json", counts)
    from oneuser.evaluation import evaluator as scorer_module
    framework = Path(scorer_module.__file__).resolve().parents[1]
    write_json(args.output / "provenance.json", {
        "protocol": PROTOCOL, "run_identity": completed["identity"],
        "release": "UserArena",
        "data_sha256": file_digest(data), "traces_sha256": file_digest(trace_path),
        "native_outputs_sha256": file_digest(output_file), "native_status_sha256": file_digest(status_file),
        "oneuser_sources": {p.relative_to(framework).as_posix(): file_digest(p)
                           for p in sorted(framework.rglob("*.py"))},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("infer", "score"))
    parser.add_argument("--method", required=True, choices=LABELS)
    parser.add_argument("--phase", required=True, choices=("replay", "rollout"))
    parser.add_argument("--userarena", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--embedding", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Prior native raw directory, read-only")
    args = parser.parse_args()
    if args.resume_from is not None and args.command != "infer":
        parser.error("--resume-from applies to infer only")
    data = load_release(args.userarena)
    from oneuser.environment import ImageStore
    store = ImageStore(root=data.parent)
    if args.command == "score" and args.input is None:
        parser.error("score requires --input pointing to a completed inference run")
    no_embedding = args.method in STA_METHODS or args.method in ALIGNUSER_METHODS or args.method == "recverse"
    if args.command == "infer":
        if args.model is None or (not no_embedding and args.embedding is None):
            parser.error("infer requires --model and RecAgent and A/B Agent also require --embedding")
        if no_embedding and args.embedding is not None:
            parser.error(f"{args.method} has no external embedding model")
        if no_embedding and not args.model.is_dir():
            parser.error("Provide the existing checkpoint directory on the inference host")
    external_sources = {}
    if args.command == "infer" and args.method == "abagent":
        from abagent.source import SOURCE_FILES, load_abagent_source
        try:
            root = load_abagent_source().root
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
        external_sources = {f"abagent/{name}": root / name for name in SOURCE_FILES}
    new_dir(args.output)
    if args.command == "score":
        score(args, data, store)
        return
    versions = {}
    for package in ("vllm", "torch", "transformers", "sentence-transformers", "faiss-cpu", "openai", "pillow"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    from oneuser import runtime
    framework = Path(runtime.__file__).resolve().parents[1]
    sources = {str(p.relative_to(ROOT)): p for p in sorted(ROOT.rglob("*.py"))}
    sources.update(external_sources)
    write_json(args.output / "run.json", dict(protocol=PROTOCOL,
        framework={str(p.relative_to(framework)): file_digest(p) for p in sorted(framework.rglob("*.py"))},
        release="UserArena",
        method=args.method, phase=args.phase,
        dataset_sha256=file_digest(data), model=str(args.model), embedding=str(args.embedding),
        python=platform.python_version(), dependencies=versions,
        sources={name: file_digest(path) for name, path in sources.items()}))
    policy = policy_for(args, data, store)
    try:
        engine = policy.backend
        sampling = {key: getattr(engine.params, key, None)
                    for key in ("temperature", "top_p", "top_k", "max_tokens", "seed", "stop")}
        model_config = getattr(engine.llm.llm_engine, "model_config", None)
        if model_config is None:
            model_config = engine.llm.llm_engine.vllm_config.model_config
        if model_config.max_model_len != 32768 or engine.params.max_tokens != 512:
            raise ValueError("Loaded engine context or generation limit differs from the evaluation recipe")
        write_json(args.output / "model.json", {
            "model": snapshot_files(args.model), "embedding": {} if no_embedding else snapshot_files(args.embedding),
            "sampling": sampling, "max_model_len": model_config.max_model_len,
        })
        if args.method in ALIGNUSER_METHODS:
            from .alignuser import verify_inputs
            verify_inputs(engine, args.model, args.output / "inputs.json", args.phase)
        elif no_embedding:
            engine.destination = args.output / "inputs.json"
        else:
            from examples.userarena.training_free.inputs import observe_inputs
            observe_inputs(policy, args.method, args.model, args.output / "inputs.json", model_config.max_model_len)
        run_native(args, data, store, policy)
    finally:
        policy.backend.close()


if __name__ == "__main__":
    main()

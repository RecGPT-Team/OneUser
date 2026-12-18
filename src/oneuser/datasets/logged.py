from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from oneuser.types import SessionData
from .bbox_logs import iter_bbox_sessions
from .multiturn_logs import load_multiturn_sessions


def detect_log_schema(sample: Mapping[str, Any]) -> str:
    """Infer the session schema, defaulting to ``bbox_gui`` for ambiguous records."""
    if "pv_ids" in sample:
        return "bbox_gui"
    catalog = sample.get("feed_catalog")
    if isinstance(sample.get("feed_long_image"), Mapping) and isinstance(catalog, list):
        if any(
            isinstance(entry, Mapping)
            and ("ipv_long_image" in entry or "ipv_capture_meta" in entry or "item_params" in entry)
            for entry in catalog
        ):
            return "bbox_gui"
    for step in sample.get("trajectory") or ():
        if isinstance(step, Mapping) and str(step.get("step_type")) in ("product_page", "nd"):
            return "multiturn"
        if isinstance(step, Mapping) and isinstance(step.get("visible_items"), list):
            vis = step["visible_items"]
            if vis and isinstance(vis[0], Mapping):
                return "multiturn"
    if "public_session_id" in sample or "screenshot_url" in sample:
        return "multiturn"
    return "bbox_gui"


def load_logged_sessions(
    path: Path | str,
    *,
    schema: str = "auto",
    image_root: Path | str | None = None,
    max_sessions: int | None = None,
    skip_defective: bool = True,
) -> list[SessionData]:
    """Load JSONL sessions. Auto mode infers the schema from the first nonempty line."""
    path = Path(path)
    resolved_schema = schema.strip().lower()
    if resolved_schema == "auto":
        resolved_schema = "bbox_gui"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    resolved_schema = detect_log_schema(json.loads(line))
                    break

    if resolved_schema == "bbox_gui":
        return list(
            iter_bbox_sessions(
                path,
                image_root=image_root,
                max_sessions=max_sessions,
                skip_defective=skip_defective,
            )
        )
    if resolved_schema == "multiturn":
        sessions = load_multiturn_sessions(path, image_root=image_root)
        return sessions[:max_sessions] if max_sessions is not None else sessions
    raise ValueError(f"Unsupported logged session schema: {schema!r}")

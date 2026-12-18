"""Standalone item catalog loader supporting text, image, video, and audio items."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from oneuser.types import Item, SessionData, UserContext

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def _resolve_asset(folder: Path, name: str | None) -> Path | None:
    if name is None:
        return None
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f"Invalid catalog asset: {name}")
    return path


def load_catalog_items(folder: Path | str = ASSETS) -> tuple[Item, ...]:
    folder = Path(folder)
    rows = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
    items: list[Item] = []
    for row in rows:
        item = Item(
            item_id=str(row.get("item_id") or ""),
            title=str(row.get("title") or ""),
            description=str(row.get("description") or ""),
            price=row.get("price", ""),
            category=str(row.get("category") or "General"),
            presentation=row.get("presentation", "image"),
            poster=_resolve_asset(folder, row.get("poster")),
            video=_resolve_asset(folder, row.get("video")),
            audio=_resolve_asset(folder, row.get("audio")),
            reviews=tuple(str(r) for r in row.get("reviews", ())),
            parameters=tuple(
                (str(p["label"]).strip(), str(p["value"]).strip())
                for p in row.get("parameters", ())
            ),
        )
        if (
            item.presentation not in ("text", "image", "video", "audio")
            or not item.item_id
            or not item.title
        ):
            raise ValueError("Invalid item identity or presentation")
        if item.presentation in ("image", "video") and item.poster is None:
            raise ValueError("Visual items need a poster")
        if item.presentation == "video" and item.video is None:
            raise ValueError("Video items need a playable video asset")
        if item.presentation == "audio" and item.audio is None:
            raise ValueError("Audio items need a playable audio asset")
        items.append(item)
    if not items or len({p.item_id for p in items}) != len(items):
        raise ValueError("Catalog must contain unique, nonempty item IDs")
    return tuple(items)


load_catalog_products = load_catalog_items


def load_catalog_session(
    folder: Path | str = ASSETS,
    *,
    feed_layout: str = "double_column",
    session_id: str = "session-01",
    user: UserContext | None = None,
    initial_state: Mapping[str, Any] | None = None,
) -> SessionData:
    if feed_layout not in ("double_column", "single_column"):
        raise ValueError(f"Unsupported catalog layout: {feed_layout}")
    folder = Path(folder)
    items = load_catalog_items(folder)
    return SessionData(
        session_id=session_id,
        dataset="catalog",
        user=user or UserContext(),
        products=items,
        feed_layout=feed_layout,
        initial_state=dict(initial_state or {}),
        image_root=folder,
    )

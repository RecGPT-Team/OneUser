"""Browser measurements for the detail page and its fixed viewport."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence


VIEWPORT_HEIGHT = 837

MIN_SCROLL_DISTANCE = 1

BLOCK_HERO = "hero"
BLOCK_PRICE = "price"
BLOCK_SKU = "sku"
BLOCK_PARAMS = "params_entry"
BLOCK_REVIEW = "review"
BLOCK_DETAIL_HEADING = "detail_heading"
BLOCK_DETAIL_IMAGE = "detail_image"


@dataclass(frozen=True)
class Block:
    """One laid-out content block, as measured in the browser."""

    kind: str
    top: int
    height: int
    ordinal: int = 0

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(frozen=True)
class PageLayout:
    """Absolute vertical layout of one product's IPV page."""

    blocks: Sequence[Block]
    total_height: int
    viewport_height: int = VIEWPORT_HEIGHT

    @property
    def max_scroll_y(self) -> int:
        return max(0, self.total_height - self.viewport_height)

    def visible_blocks(self, scroll_y: int) -> List[Block]:
        """Blocks intersecting the viewport at ``scroll_y``."""
        top = max(0, scroll_y)
        bottom = top + self.viewport_height
        visible = []
        for block in self.blocks:
            overlap = min(block.bottom, bottom) - max(block.top, top)
            if overlap <= 0:
                continue
            visible.append(block)
        return visible

    @classmethod
    def from_measurement(cls, entry: dict) -> "PageLayout":
        """Build a layout from one browser-measured manifest entry."""
        blocks = tuple(
            Block(
                kind=str(item["kind"]),
                top=int(item["top"]),
                height=int(item["height"]),
                ordinal=int(item.get("ordinal") or 0),
            )
            for item in entry.get("blocks") or ()
        )
        return cls(
            blocks=blocks,
            total_height=int(entry["total_height"]),
            viewport_height=int(entry.get("viewport_height") or VIEWPORT_HEIGHT),
        )


def load_layout_manifest(path) -> Dict[str, PageLayout]:
    """Read measured layouts by product ID. Reject screenshot indexes."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(
            "{} is not a layout manifest: expected an object keyed by biz_id, got {}"
            .format(path, type(raw).__name__)
        )
    bad = [key for key, entry in raw.items() if not isinstance(entry, dict)]
    if bad:
        raise ValueError(
            "{} is not a layout manifest: {}/{} entries are not measurement objects".format(
                path, len(bad), len(raw)
            )
        )
    return {
        str(biz_id): PageLayout.from_measurement(entry)
        for biz_id, entry in raw.items()
        if entry.get("total_height")
    }


BLOCK_HEIGHT_TOLERANCE = 37 + 55 + 1


def with_measured_blocks(
    layout: "PageLayout", measured: Optional["PageLayout"],
    tolerance: int = BLOCK_HEIGHT_TOLERANCE,
) -> tuple:
    """Return the layout and whether it adopted the measured blocks.

    The capture sets the page height for both text and screenshots. Discard
    block positions when the height mismatch exceeds the tolerance.
    """
    if measured is None or not measured.blocks:
        return layout, False
    if measured.total_height <= 0:
        return layout, False
    if abs(measured.total_height - layout.total_height) > tolerance:
        return layout, False
    return (
        PageLayout(
            blocks=measured.blocks,
            total_height=layout.total_height,
            viewport_height=layout.viewport_height,
        ),
        True,
    )


def pixels_from_scroll_ratio(
    ratio: object, viewport_height: int = VIEWPORT_HEIGHT
) -> Optional[int]:
    """Convert a logged ratio in (0, 1] using the replay viewport.

    Invalid ratios produce no training label.
    """
    try:
        value = float(ratio)
        viewport = int(viewport_height)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or not 0 < value <= 1 or viewport < 1:
        return None
    return max(MIN_SCROLL_DISTANCE, int(round(value * viewport)))


def scroll_delta(
    distance: Optional[int], viewport_height: int = VIEWPORT_HEIGHT
) -> int:
    """Clamp the rollout distance to one viewport, also the default.

    Replay uses the logged ratio for training labels.
    """
    viewport = max(MIN_SCROLL_DISTANCE, int(viewport_height))
    if distance is None:
        return viewport
    try:
        value = int(distance)
    except (TypeError, ValueError):
        return viewport
    if value <= 0:
        return viewport
    return min(viewport, max(MIN_SCROLL_DISTANCE, value))

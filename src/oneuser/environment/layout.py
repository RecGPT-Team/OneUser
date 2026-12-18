"""Feed and detail layouts, card visibility, and click targets."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from oneuser.types import Product

LOGGED_SCREEN_WIDTH = 402
LOGGED_SCREEN_HEIGHT = 874
LOGGED_CHROME_TOP = 126.734
LOGGED_CHROME_BOTTOM = 53.766
LOGGED_FEED_VIEWPORT_HEIGHT = LOGGED_SCREEN_HEIGHT - LOGGED_CHROME_TOP - LOGGED_CHROME_BOTTOM
LOGGED_SCROLL_STEP = 331
LOGGED_DEFAULT_CARD_HEIGHT = 328.0
DETAIL_VIEWPORT_HEIGHT = 837

GRID_SCREEN_WIDTH = 640
GRID_SCREEN_HEIGHT = 548
GRID_HEADER_HEIGHT = 72
GRID_MARGIN_X = 24
GRID_COL_GAP = 16
GRID_CARD_HEIGHT = 213
GRID_ROW_STRIDE = 229
GRID_VIEWPORT_HEIGHT = GRID_ROW_STRIDE * 2

MIN_SCROLL_DISTANCE = 1
EXPOSURE_VISIBLE = 0.5

BLOCK_HERO = "hero"
BLOCK_PRICE = "price"
BLOCK_SKU = "sku"
BLOCK_PARAMS = "params_entry"
BLOCK_REVIEW = "review"
BLOCK_DETAIL_HEADING = "detail_heading"
BLOCK_DETAIL_IMAGE = "detail_image"


def visible_height(
    bbox: Optional[Mapping[str, float]],
    scroll_y: float,
    viewport_height: float = LOGGED_FEED_VIEWPORT_HEIGHT,
    default_height: float = LOGGED_DEFAULT_CARD_HEIGHT,
) -> float:
    """Height of the intersection between a card bbox and the content viewport."""
    if not bbox:
        return 0.0
    top = float(bbox.get("y", 0.0))
    height = float(bbox.get("height", default_height))
    view_top = float(scroll_y)
    view_bottom = view_top + float(viewport_height)
    return max(0.0, min(top + height, view_bottom) - max(top, view_top))


def exposure_ratio(
    bbox: Optional[Mapping[str, float]],
    scroll_y: float,
    viewport_height: float = LOGGED_FEED_VIEWPORT_HEIGHT,
    default_height: float = LOGGED_DEFAULT_CARD_HEIGHT,
) -> float:
    """Fraction of the card inside the content viewport."""
    if not bbox:
        return 0.0
    height = float(bbox.get("height", default_height)) or 1.0
    return visible_height(bbox, scroll_y, viewport_height, default_height) / height


def is_visible(
    bbox: Optional[Mapping[str, float]],
    scroll_y: float,
    viewport_height: float = LOGGED_FEED_VIEWPORT_HEIGHT,
    default_height: float = LOGGED_DEFAULT_CARD_HEIGHT,
) -> bool:
    """Whether at least 50% of the card is inside the content viewport."""
    return (
        exposure_ratio(bbox, scroll_y, viewport_height, default_height)
        >= EXPOSURE_VISIBLE
    )


def is_clickable(
    bbox: Optional[Mapping[str, float]],
    scroll_y: float,
    viewport_height: float = LOGGED_FEED_VIEWPORT_HEIGHT,
    default_height: float = LOGGED_DEFAULT_CARD_HEIGHT,
) -> bool:
    """Whether any pixel of the card is inside the content viewport."""
    return visible_height(bbox, scroll_y, viewport_height, default_height) > 0.0


@dataclass(frozen=True)
class ScreenBox:
    item_id: str
    index: int
    left: int
    top: int
    right: int
    bottom: int

    def contains(self, x: float, y: float) -> bool:
        return self.left <= x < self.right and self.top <= y < self.bottom


class FeedLayout:
    """Position feed cards using logged bounding boxes or a one- or two-column grid."""

    def __init__(
        self,
        kind: str,
        products: Sequence[Product],
        *,
        geometry_meta: Optional[Mapping[str, object]] = None,
    ) -> None:
        meta = dict(geometry_meta or {})
        self.kind = kind
        if kind in ("double_column", "single_column"):
            columns = 2 if kind == "double_column" else 1
            card_width = (
                GRID_SCREEN_WIDTH - 2 * GRID_MARGIN_X - (columns - 1) * GRID_COL_GAP
            ) // columns
            placed: List[Product] = []
            for idx, item in enumerate(products):
                row, col = divmod(idx, columns)
                x = GRID_MARGIN_X + col * (card_width + GRID_COL_GAP)
                y = row * GRID_ROW_STRIDE
                placed.append(
                    replace(
                        item,
                        bbox={
                            "x": float(x),
                            "y": float(y),
                            "width": float(card_width),
                            "height": float(GRID_CARD_HEIGHT),
                        },
                    )
                )
            total_rows = (len(placed) + columns - 1) // columns
            self.products: Tuple[Product, ...] = tuple(placed)
            self.screen_width = int(meta.get("screen_width", GRID_SCREEN_WIDTH))
            self.screen_height = int(meta.get("screen_height", GRID_SCREEN_HEIGHT))
            self.chrome_top = float(meta.get("chrome_top", GRID_HEADER_HEIGHT))
            self.viewport_height = float(
                meta.get("viewport_height", GRID_VIEWPORT_HEIGHT)
            )
            self.scroll_step = int(meta.get("scroll_step", GRID_ROW_STRIDE))
            self.max_scroll_y = int(
                meta.get("max_scroll_y", max(0, total_rows - 2) * GRID_ROW_STRIDE)
            )
            self.max_scroll_distance = int(
                meta.get("max_scroll_distance", round(self.viewport_height))
            )
            self.default_card_height = float(GRID_CARD_HEIGHT)
        elif kind == "logged_bbox":
            self.products = tuple(products)
            self.screen_width = int(meta.get("screen_width", LOGGED_SCREEN_WIDTH))
            self.screen_height = int(meta.get("screen_height", LOGGED_SCREEN_HEIGHT))
            self.chrome_top = float(meta.get("chrome_top", LOGGED_CHROME_TOP))
            self.viewport_height = float(
                meta.get("viewport_height", LOGGED_FEED_VIEWPORT_HEIGHT)
            )
            self.scroll_step = int(meta.get("scroll_step", LOGGED_SCROLL_STEP))
            self.max_scroll_y = int(meta.get("max_scroll_y", 0))
            self.max_scroll_distance = int(
                meta.get("max_scroll_distance", round(self.viewport_height))
            )
            self.default_card_height = float(
                meta.get("default_card_height", LOGGED_DEFAULT_CARD_HEIGHT)
            )
        else:
            raise ValueError(f"Unknown feed layout: {kind}")

        self._index_by_id = {p.item_id: i for i, p in enumerate(self.products)}

    def visible_products(self, scroll_y: float) -> List[Product]:
        return [
            p
            for p in self.products
            if is_visible(
                p.bbox, scroll_y, self.viewport_height, self.default_card_height
            )
        ]

    def clickable_products(self, scroll_y: float) -> List[Product]:
        return [
            p
            for p in self.products
            if is_clickable(
                p.bbox, scroll_y, self.viewport_height, self.default_card_height
            )
        ]

    def screen_boxes(
        self, scroll_y: float, *, visible_only: bool = True
    ) -> Tuple[ScreenBox, ...]:
        items = (
            self.visible_products(scroll_y)
            if visible_only
            else self.clickable_products(scroll_y)
        )
        boxes: List[ScreenBox] = []
        for item in items:
            if not item.bbox:
                continue
            x = int(round(item.bbox["x"]))
            y = int(round(self.chrome_top + item.bbox["y"] - scroll_y))
            w = int(round(item.bbox.get("width", 196.5)))
            h = int(round(item.bbox.get("height", self.default_card_height)))
            boxes.append(
                ScreenBox(
                    item_id=item.item_id,
                    index=self._index_by_id[item.item_id],
                    left=x,
                    top=y,
                    right=x + w,
                    bottom=y + h,
                )
            )
        return tuple(boxes)

    def hit_test(
        self,
        x: float,
        y: float,
        scroll_y: float,
        *,
        normalized: bool = False,
    ) -> Optional[Product]:
        """Match a click in screen pixels or 0–1000 content coordinates to a product."""
        if normalized:
            px_x = (float(x) / 1000.0) * self.screen_width
            doc_y = (float(y) / 1000.0) * self.viewport_height + scroll_y
        else:
            px_x = float(x)
            if float(y) < self.chrome_top or float(y) >= self.chrome_top + self.viewport_height:
                return None
            doc_y = float(y) - self.chrome_top + scroll_y

        for item in self.clickable_products(scroll_y):
            bbox = item.bbox
            if not bbox:
                continue
            bx = float(bbox["x"])
            by = float(bbox["y"])
            bw = float(bbox.get("width", 196.5))
            bh = float(bbox.get("height", self.default_card_height))
            if bx <= px_x < bx + bw and by <= doc_y < by + bh:
                return item
        return None


@dataclass(frozen=True)
class LayoutBlock:
    """One laid-out content block on a product's Detail page."""

    kind: str
    top: int
    height: int
    ordinal: int = 0

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(frozen=True)
class PageLayout:
    """Absolute vertical layout of one product's Detail page."""

    blocks: Sequence[LayoutBlock]
    total_height: int
    viewport_height: int = DETAIL_VIEWPORT_HEIGHT

    @property
    def max_scroll_y(self) -> int:
        return max(0, self.total_height - self.viewport_height)

    def visible_blocks(self, scroll_y: int) -> List[LayoutBlock]:
        top = max(0, scroll_y)
        bottom = top + self.viewport_height
        return [
            block
            for block in self.blocks
            if min(block.bottom, bottom) - max(block.top, top) > 0
        ]

    @classmethod
    def from_measurement(cls, entry: Mapping[str, object]) -> "PageLayout":
        blocks = tuple(
            LayoutBlock(
                kind=str(item["kind"]),
                top=int(item["top"]),
                height=int(item["height"]),
                ordinal=int(item.get("ordinal") or 0),
            )
            for item in (entry.get("blocks") or ())
        )
        return cls(
            blocks=blocks,
            total_height=int(entry["total_height"]),
            viewport_height=int(entry.get("viewport_height") or DETAIL_VIEWPORT_HEIGHT),
        )


def load_layout_manifest(path: Path | str) -> Dict[str, PageLayout]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        str(item_id): PageLayout.from_measurement(entry)
        for item_id, entry in raw.items()
        if entry.get("total_height")
    }


def with_measured_blocks(
    layout: PageLayout,
    measured: Optional[PageLayout],
    tolerance: int = 93,
) -> Tuple[PageLayout, bool]:
    if measured is None or not measured.blocks or measured.total_height <= 0:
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

"""IPV snapshots and their policy-visible text."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from . import ipv_geometry as geometry

SUBPAGE_MAIN = "main"
SUBPAGE_COMMENT_LIST = "comment_list"
SUBPAGE_COMMENT_DETAIL = "comment_detail"

ACTION_LABELS = {
    "ipv_scroll_down": "Scroll down", "ipv_scroll_up": "Scroll up",
    "ipv_swipe_pic": "Swipe the main image", "ipv_click_pic": "Open the main image",
    "ipv_zoom_pic": "Zoom in on the main image", "ipv_click_param": "View parameters",
    "ipv_enter_comment": "Open the review list", "ipv_click_comment": "View a review",
    "ipv_cart": "Add to cart", "ipv_buy": "Buy",
}


@dataclass(frozen=True)
class ReviewEntry:
    """One review, addressable by a short alias in the observation."""

    alias: str
    rate_id: str
    review_key: str
    content: str
    content_pv: Optional[int] = None

    @property
    def key(self) -> str:
        return self.rate_id or self.review_key or self.alias


@dataclass(frozen=True)
class VisibleBlock:
    """A content block currently inside the viewport, with its rendered text."""

    kind: str
    text: str
    ordinal: int = 0


@dataclass(frozen=True)
class PageSnapshot:
    """Policy-visible IPV state backed by one earlier logged step."""

    biz_id: str
    title: str
    source_step_index: int
    source_action: str
    screenshot_url: str
    price: object = None
    category: str = ""
    subpage: str = SUBPAGE_MAIN
    scroll_y: int = 0
    total_height: int = 0
    viewport_height: int = geometry.VIEWPORT_HEIGHT
    tile_index: Optional[int] = None
    visible: Sequence[VisibleBlock] = field(default_factory=tuple)
    hero_index: Optional[int] = None
    hero_opened: bool = False
    hero_zoomed: bool = False
    params_open: bool = False
    parameters: Sequence[Tuple[str, str]] = field(default_factory=tuple)
    sku_open: bool = False
    sku_options: Sequence[Tuple[str, str]] = field(default_factory=tuple)
    selected_cta: str = ""
    reviews: Sequence[ReviewEntry] = field(default_factory=tuple)
    open_review: Optional[ReviewEntry] = None
    pic_url: str = ""
    content_pv: Optional[int] = None
    action_history: Sequence[Tuple[str, int]] = field(default_factory=tuple)

    @property
    def screen_position(self) -> float:
        return self.scroll_y / self.viewport_height + 1

    @property
    def screen_count(self) -> float:
        return max(1.0, self.total_height / self.viewport_height)

    @property
    def screens_below(self) -> float:
        return max(0.0, self.screen_count - self.screen_position)


def visible_review_aliases(page_snapshot: Optional[PageSnapshot]) -> Tuple[str, ...]:
    if page_snapshot is None:
        return ()
    if page_snapshot.subpage == SUBPAGE_COMMENT_LIST:
        return tuple(review.alias for review in page_snapshot.reviews)
    if page_snapshot.subpage != SUBPAGE_MAIN:
        return ()
    visible = {
        review.alias
        for review in page_snapshot.reviews
        if any(
            "{}「".format(review.alias) in block.text
            for block in page_snapshot.visible
        )
    }
    return tuple(
        review.alias for review in page_snapshot.reviews if review.alias in visible
    )


def _price_text(price: object) -> str:
    if price is None or price == "":
        return "Price to be confirmed"
    try:
        value = float(price)
    except (TypeError, ValueError):
        return "¥{}".format(price)
    return "¥{:g}".format(value)


def _short_category(category: str) -> str:
    return (category or "").split("-")[0]


def render_visible_block(
    block: geometry.Block,
    snapshot_parts: dict,
) -> Optional[VisibleBlock]:
    """Render one visible block or return None for an empty block."""
    kind = block.kind
    if kind == geometry.BLOCK_HERO:
        hero_index = snapshot_parts.get("hero_index")
        if hero_index is None:
            return VisibleBlock(kind, "Main product image")
        return VisibleBlock(kind, "Main image: No. {}".format(hero_index + 1))
    if kind == geometry.BLOCK_PRICE:
        price = snapshot_parts.get("price")
        return VisibleBlock(kind, "Price: {}".format(_price_text(price))) if price not in (None, "") else None
    if kind == geometry.BLOCK_SKU:
        sku = snapshot_parts.get("sku") or ()
        if not sku:
            return None
        summary = " ".join("{} {}".format(label, value) for label, value in sku)
        return VisibleBlock(kind, "Selected options: {}".format(summary))
    if kind == geometry.BLOCK_PARAMS:
        parameters = snapshot_parts.get("parameters") or ()
        if not parameters:
            return None
        preview = " / ".join(
            "{} {}".format(label, value) for label, value in parameters[:3]
        )
        return VisibleBlock(kind, "Product parameters entry: {} ({} in total)".format(
            preview, len(parameters)))
    if kind == geometry.BLOCK_REVIEW:
        reviews = snapshot_parts.get("reviews") or ()
        if not reviews:
            return None
        first = reviews[0]
        return VisibleBlock(kind, "Review section: {}「{}」".format(first.alias, first.content))
    return None


def render_snapshot(snapshot: PageSnapshot, step_number: int) -> str:
    """Serialize a snapshot into the observation text shown to the policy."""
    if snapshot.subpage == SUBPAGE_COMMENT_LIST:
        return _render_comment_list(snapshot, step_number)
    if snapshot.subpage == SUBPAGE_COMMENT_DETAIL:
        return _render_comment_detail(snapshot, step_number)
    return _render_main(snapshot, step_number)


def _header(snapshot: PageSnapshot, step_number: int, page_label: str) -> List[str]:
    lines = ["{} (step {})".format(page_label, step_number)]
    facts = ["Product: 「{}」".format(snapshot.title)]
    if snapshot.price not in (None, ""):
        facts.append(_price_text(snapshot.price))
    if snapshot.category:
        facts.append("Category: {}".format(_short_category(snapshot.category)))
    lines.append("  ".join(facts))
    return lines


def _render_main(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV product detail page")
    state_facts = []
    if snapshot.tile_index is not None:
        state_facts.append("Current screenshot segment: No. {}".format(snapshot.tile_index + 1))
    elif snapshot.total_height:
        state_facts.append(
            "Scroll position: screen {:.1f} of {:.1f} ({:.1f} screens remaining below)".format(
                snapshot.screen_position, snapshot.screen_count, snapshot.screens_below
            )
        )
    hero_visible = snapshot.tile_index == 0 or any(
        block.kind == geometry.BLOCK_HERO for block in snapshot.visible
    )
    if (
        hero_visible
        and snapshot.hero_index is not None
        and not snapshot.hero_opened
        and not snapshot.hero_zoomed
    ):
        state_facts.append("Currently visible main image: No. {}".format(snapshot.hero_index + 1))
    if state_facts:
        lines.append("; ".join(state_facts))

    if snapshot.visible:
        lines.extend(["", "Visible on the current screen:"])
        lines.extend("- {}".format(block.text) for block in snapshot.visible)

    if snapshot.params_open:
        lines.append("")
        if snapshot.parameters:
            lines.append("Parameter drawer (open, {} entries in total):".format(len(snapshot.parameters)))
            lines.extend("- {}: {}".format(label, value) for label, value in snapshot.parameters)
        else:
            lines.append("Parameter drawer: open (parameter text was not recorded in structured form)")

    if snapshot.sku_open:
        lines.append("")
        if snapshot.sku_options:
            lines.append("Product option selector (open):")
            lines.extend("- {}: {}".format(label, value) for label, value in snapshot.sku_options)
        else:
            lines.append("Product option selector: open (option text was not recorded in structured form)")
    elif snapshot.sku_options:
        lines.append("Selected options: {}".format("; ".join(
            "{}: {}".format(label, value) for label, value in snapshot.sku_options
        )))

    if snapshot.hero_zoomed:
        lines.append("Main image viewer: zoomed in{}".format(
            ", image No. {}".format(snapshot.hero_index + 1)
            if snapshot.hero_index is not None else ""))
    elif snapshot.hero_opened:
        lines.append("Main image viewer: open{}".format(
            ", image No. {}".format(snapshot.hero_index + 1)
            if snapshot.hero_index is not None else ""))

    if snapshot.selected_cta:
        lines.append("Most recent selection: {}".format(
            "Add to cart" if snapshot.selected_cta == "cart" else "Buy now"
        ))
    if snapshot.params_open:
        lines.append("Bottom action bar: obscured by the parameter drawer")
    elif snapshot.selected_cta == "cart":
        lines.append("Always visible: bottom action bar (Add to cart (already added) / Buy now)")
    elif snapshot.selected_cta == "buy":
        lines.append("Always visible: bottom action bar (Add to cart / Buy now (already purchased))")
    else:
        lines.append("Always visible: bottom action bar (Add to cart / Buy now)")
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _history_lines(snapshot: PageSnapshot) -> List[str]:
    """Compact record of what the agent already did to this product."""
    if not snapshot.action_history:
        return []
    parts = []
    for action, count in snapshot.action_history:
        label = ACTION_LABELS.get(action, action)
        parts.append(label if count == 1 else "{}×{}".format(label, count))
    return ["What you have already done with this product: {}".format(", ".join(parts))]


def _render_comment_list(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV review list page")
    if snapshot.reviews:
        lines.append("Currently visible reviews:")
        lines.extend(
            "- {}: 「{}」".format(review.alias, review.content)
            for review in snapshot.reviews
        )
    else:
        lines.append("Review list page (no structured reviews recorded)")
    lines.extend(_off_page_bar_lines())
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _render_comment_detail(snapshot: PageSnapshot, step_number: int) -> str:
    lines = _header(snapshot, step_number, "IPV review detail page")
    review = snapshot.open_review
    if review is None:
        lines.append("Review details (review text was not recorded in structured form)")
    else:
        lines.append("Review text: 「{}」".format(review.content))
    if snapshot.content_pv is not None:
        lines.append("Review content position: entry No. {}".format(snapshot.content_pv + 1))
    lines.extend(_off_page_bar_lines())
    lines.extend(_history_lines(snapshot))
    return "\n".join(lines)


def _off_page_bar_lines() -> List[str]:
    """Cart and buy implicitly return to the detail page from a subpage."""
    return [
        "Bottom action bar: not visible (you have left the product detail page)",
        "Add to cart / Buy now are still available. Either action returns to the product detail page first.",
    ]


def review_alias(index: int) -> str:
    """Map the review position to a short, one-based alias."""
    return "C{}".format(index + 1)


def build_reviews(items: Sequence[object]) -> Tuple[ReviewEntry, ...]:
    """Build aliases for the ordered reviews visible before the IPV visit."""
    entries = []
    seen = set()
    for item in items:
        rate_id = str(getattr(item, "rate_id", "") or "")
        review_key = str(getattr(item, "review_key", "") or "")
        content = str(getattr(item, "content", "") or "").strip()
        if not content:
            continue
        identity = rate_id or review_key or content
        if identity in seen:
            continue
        seen.add(identity)
        entries.append(ReviewEntry(
            alias=review_alias(len(entries)),
            rate_id=rate_id,
            review_key=review_key,
            content=content,
            content_pv=getattr(item, "content_pv", None),
        ))
    return tuple(entries)

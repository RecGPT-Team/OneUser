"""Render observations from catalog items or recorded screenshots."""

from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from http.client import HTTPException, HTTPSConnection
import io
from ipaddress import ip_address
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import socket
import stat
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont, ImageOps

from oneuser.types import Block, Blocks, Observation, Product
from .actions import ACTION_LABELS
from .layout import (
    BLOCK_HERO,
    BLOCK_PARAMS,
    BLOCK_PRICE,
    BLOCK_REVIEW,
    BLOCK_SKU,
    GRID_SCREEN_HEIGHT,
    GRID_SCREEN_WIDTH,
    DETAIL_VIEWPORT_HEIGHT,
    LOGGED_CHROME_BOTTOM,
    LOGGED_CHROME_TOP,
    LOGGED_SCREEN_HEIGHT,
    LOGGED_SCREEN_WIDTH,
    FeedLayout,
    LayoutBlock,
    PageLayout,
)

SUBPAGE_MAIN = "main"
SUBPAGE_COMMENT_LIST = "comment_list"

HTTP_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
DEFAULT_IMAGE_HOSTS = frozenset({"img.alicdn.com"})
STATUS_BAR_HEIGHT = LOGGED_SCREEN_HEIGHT - DETAIL_VIEWPORT_HEIGHT
PURCHASE_BAR_HEIGHT = 55


def top_category(value: Any) -> str:
    return str(value or "").split("-")[0]


def review_alias(index: int) -> str:
    return f"C{index + 1}"


@dataclass(frozen=True)
class ReviewEntry:
    review_index: int
    content: str

    @property
    def alias(self) -> str:
        return review_alias(self.review_index)


def build_reviews(items: Sequence[str]) -> Tuple[ReviewEntry, ...]:
    return tuple(ReviewEntry(review_index=idx, content=text) for idx, text in enumerate(items))


def png_data_url(image: Image.Image) -> str:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class MissingAssetError(RuntimeError):
    """A required visual asset could not be loaded."""


def _canonical_https_prefix(prefix: str) -> str:
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("URL mount prefix must be a nonempty HTTPS URL")
    if any(ord(c) <= 32 or ord(c) == 127 or c in "\\?%#" for c in prefix):
        raise ValueError("URL mount prefix must not contain query, fragment, backslash, or percent escapes")
    url = urlsplit(prefix.rstrip("/") + "/")
    if (
        url.scheme != "https"
        or url.username is not None
        or url.password is not None
        or not url.hostname
        or url.port not in (None, 443)
        or url.netloc.lower() not in (url.hostname, f"{url.hostname}:443")
        or url.query
        or url.fragment
        or "//" in url.path
    ):
        raise ValueError("URL mount prefix must use a canonical https:// host on port 443")
    segments = [seg for seg in url.path.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError("URL mount prefix must not contain dot segments")
    return f"https://{url.hostname}{url.path}"


def _validate_image_url(source: str, allowed_hosts: frozenset[str]):
    url = urlsplit(source)
    if not url.scheme and not url.netloc:
        return None
    if (
        url.scheme != "https"
        or any(ord(c) <= 32 or ord(c) == 127 for c in source)
        or url.username is not None
        or url.password is not None
        or url.hostname not in allowed_hosts
        or url.port not in (None, 443)
        or url.netloc.lower() not in (url.hostname, f"{url.hostname}:443")
    ):
        raise ValueError("Image URL must use an allowed HTTPS host on port 443")
    return url


def _public_address(address: str) -> bool:
    if "%" in address:
        return False
    ip = ip_address(address)
    if (
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
    ):
        return False
    if ip.version == 6 and (ip.ipv4_mapped is not None or ip.is_site_local):
        return False
    return True


class _PublicHTTPSConnection(HTTPSConnection):
    def connect(self) -> None:
        addresses = socket.getaddrinfo(
            self.host, self.port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        )
        if not addresses:
            raise OSError("Image host has no addresses")
        if any(
            family not in (socket.AF_INET, socket.AF_INET6)
            or not _public_address(sockaddr[0])
            or (family == socket.AF_INET6 and sockaddr[3] != 0)
            for family, _, _, _, sockaddr in addresses
        ):
            raise ValueError("Image host resolves to a non-public address")
        last_error: OSError | None = None
        for family, kind, protocol, _, sockaddr in addresses:
            sock = socket.socket(family, kind, protocol)
            try:
                sock.settimeout(self.timeout)
                sock.connect(sockaddr)
                self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError as exc:
                sock.close()
                last_error = exc
        if last_error is not None:
            raise last_error


def _read_remote_image(url, timeout: int) -> bytes:
    conn = _PublicHTTPSConnection(url.hostname, port=443, timeout=timeout)
    try:
        target = (url.path or "/") + (f"?{url.query}" if url.query else "")
        conn.request("GET", target, headers={"User-Agent": HTTP_USER_AGENT})
        with conn.getresponse() as resp:
            if 300 <= resp.status < 400:
                raise ValueError("Image redirects are disabled")
            if resp.status != 200:
                raise OSError(f"Image server returned HTTP {resp.status}")
            return resp.read()
    finally:
        conn.close()


class ImageStore:
    """Bounded LRU image store for local session captures and allowlisted HTTPS assets."""

    def __init__(
        self,
        root: Path | str = ".",
        *,
        sources: Mapping[str, str] | None = None,
        fetch: Callable[[str], Image.Image] | None = None,
        cache_dir: Path | str | None = None,
        max_cached_images: int = 8,
        timeout: int = 30,
        allowed_hosts: frozenset[str] = DEFAULT_IMAGE_HOSTS,
        url_prefix_mounts: Mapping[str, Path | str] | None = None,
        offline: bool = False,
    ) -> None:
        try:
            self.root = Path(root).resolve()
        except (OSError, RuntimeError) as exc:
            raise MissingAssetError(f"Cannot resolve image root ({type(exc).__name__})") from None
        self.sources = dict(sources or {})
        self.fetch = fetch
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_cached_images = max_cached_images
        self.timeout = timeout
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.offline = bool(offline)
        mounts: list[tuple[str, Path]] = []
        seen_prefixes: set[str] = set()
        for prefix, mount_dir in (url_prefix_mounts or {}).items():
            norm_prefix = _canonical_https_prefix(prefix)
            if norm_prefix in seen_prefixes:
                raise ValueError("Duplicate URL mount prefix")
            seen_prefixes.add(norm_prefix)
            mount_root = Path(mount_dir).resolve()
            if not mount_root.is_dir():
                raise ValueError("URL mount target must be an existing directory")
            mounts.append((norm_prefix, mount_root))
        self.url_prefix_mounts: tuple[tuple[str, Path], ...] = tuple(
            sorted(mounts, key=lambda item: len(item[0]), reverse=True)
        )
        self._cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._sizes: dict[str, tuple[int, int]] = {}

    def _local_path(self, source: str) -> Path:
        path = Path(source)
        win = PureWindowsPath(source)
        if path.is_absolute() or win.drive or win.root:
            raise ValueError("Local images must use paths relative to the image root")
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("Local image path escapes the image root")
        return resolved

    def _mounted_url_path(self, source: str) -> Optional[Path]:
        if not self.url_prefix_mounts:
            return None
        url = urlsplit(source)
        if not url.scheme and not url.netloc:
            return None
        if (
            url.scheme != "https"
            or url.username is not None
            or url.password is not None
            or not url.hostname
            or url.port not in (None, 443)
            or url.netloc.lower() not in (url.hostname, f"{url.hostname}:443")
        ):
            return None
        candidate = f"https://{url.hostname}{url.path}"
        for prefix, mount_root in self.url_prefix_mounts:
            if candidate.startswith(prefix) or candidate == prefix.rstrip("/"):
                if (
                    any(ord(c) <= 32 or ord(c) == 127 or c in "\\%" for c in source)
                    or url.query
                    or url.fragment
                ):
                    raise ValueError("Mounted HTTPS image URL must not contain query, fragment, backslash, or escapes")
                rel = candidate[len(prefix) :]
                if not rel or rel.startswith("/") or rel.endswith("/") or "//" in rel:
                    raise ValueError("Invalid object key in mounted HTTPS image URL")
                parts = PurePosixPath(rel).parts
                if not parts or any(part in {"", ".", ".."} for part in parts):
                    raise ValueError("Invalid path segment in mounted HTTPS image URL")
                resolved = (mount_root / PurePosixPath(rel)).resolve()
                if not resolved.is_relative_to(mount_root):
                    raise ValueError("Mounted image path escapes mount root")
                st = resolved.stat()
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError("Mounted image target must be a regular file")
                return resolved
        return None

    def load(self, reference: str) -> Image.Image:
        source = self.sources.get(reference, reference)
        if not isinstance(source, str) or not source:
            raise MissingAssetError("Image source is missing")
        key = sha256(source.encode()).hexdigest()
        try:
            mounted = self._mounted_url_path(source)
            url = None
            path = None
            if mounted is None and self.fetch is None:
                url = _validate_image_url(source, self.allowed_hosts)
                path = self._local_path(source) if url is None else None
            if source in self._cache:
                self._cache.move_to_end(source)
                self._sizes[reference] = self._cache[source].size
                return self._cache[source]
            if mounted is not None:
                payload = mounted.read_bytes()
                with Image.open(io.BytesIO(payload)) as opened:
                    image = opened.convert("RGB")
            elif self.fetch is not None:
                if self.offline:
                    raise ValueError("External image fetcher is disabled in offline mode")
                image = self.fetch(source).convert("RGB")
            else:
                cached = self.cache_dir / f"{key}.image" if self.cache_dir else None
                if cached and cached.is_file():
                    payload = cached.read_bytes()
                elif url is not None:
                    if self.offline:
                        raise ValueError("Remote image fetching is disabled in offline mode")
                    payload = _read_remote_image(url, self.timeout)
                else:
                    assert path is not None
                    payload = path.read_bytes()
                with Image.open(io.BytesIO(payload)) as opened:
                    image = opened.convert("RGB")
                if cached and not cached.exists():
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    cached.write_bytes(payload)
        except (OSError, ValueError, HTTPException) as exc:
            raise MissingAssetError(
                f"Cannot load image asset {key[:12]} ({type(exc).__name__})"
            ) from None
        self._cache[source] = image
        self._sizes[reference] = image.size
        while len(self._cache) > self.max_cached_images:
            self._cache.popitem(last=False)
        return image

    def size(self, reference: str) -> tuple[int, int]:
        if reference not in self._sizes:
            self.load(reference)
        return self._sizes[reference]

    def document(self, reference: str | tuple[str, ...], *, meta: Mapping[str, Any] | None = None) -> "VerticalImage":
        return VerticalImage(self, reference, meta=meta)


class VerticalImage:
    """Contiguous top-to-bottom long-page image slicer."""

    def __init__(
        self,
        store: ImageStore,
        reference: str | tuple[str, ...],
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        if not reference:
            raise MissingAssetError("Long image reference is missing")
        self.store = store
        self.parts = (reference,) if isinstance(reference, str) else tuple(reference)
        meta = meta or {}
        heights = meta.get("part_heights")
        width = meta.get("image_width")
        if heights is not None and width is not None:
            self._heights = tuple(int(h) for h in heights)
            self.width = int(width)
        else:
            sizes = [store.size(p) for p in self.parts]
            self.width = sizes[0][0]
            self._heights = tuple(h for _, h in sizes)
        self.height = sum(self._heights)

    def crop(self, box: Tuple[int, int, int, int]) -> Image.Image:
        left, top, right, bottom = (int(v) for v in box)
        result = Image.new("RGB", (right - left, bottom - top))
        offset = 0
        for ref, height in zip(self.parts, self._heights):
            start, end = max(top, offset), min(bottom, offset + height)
            if start < end:
                part = self.store.load(ref)
                piece = part.crop((left, start - offset, right, end - offset))
                result.paste(piece, (0, start - top))
            offset += height
        return result


@dataclass(frozen=True)
class Capture:
    url: str | tuple[str, ...]
    image_width: int
    image_height: int

    @property
    def content_height(self) -> int:
        return max(0, self.image_height - STATUS_BAR_HEIGHT)

    @property
    def max_scroll_y(self) -> int:
        return max(0, self.content_height - DETAIL_VIEWPORT_HEIGHT)

    def page_layout(self) -> PageLayout:
        return PageLayout(blocks=(), total_height=self.content_height)


def _composite_capture_screen(doc: VerticalImage, capture: Capture, scroll_y: int) -> Image.Image:
    width = capture.image_width
    offset = min(max(0, int(scroll_y)), capture.max_scroll_y)
    top = STATUS_BAR_HEIGHT + offset
    screen = Image.new("RGB", (width, LOGGED_SCREEN_HEIGHT))
    screen.paste(doc.crop((0, 0, width, STATUS_BAR_HEIGHT)), (0, 0))
    screen.paste(doc.crop((0, top, width, top + DETAIL_VIEWPORT_HEIGHT)), (0, STATUS_BAR_HEIGHT))
    bar_top = capture.image_height - PURCHASE_BAR_HEIGHT
    screen.paste(
        doc.crop((0, bar_top, width, capture.image_height)),
        (0, LOGGED_SCREEN_HEIGHT - PURCHASE_BAR_HEIGHT),
    )
    return screen


@lru_cache(maxsize=16)
def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _paste_poster(canvas: Image.Image, path: Path | str | None, box: Tuple[int, int, int, int]) -> None:
    x, y, w, h = box
    if path:
        with Image.open(path) as src:
            canvas.paste(ImageOps.fit(src.convert("RGB"), (w, h)), (x, y))


def _draw_wrapped(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    width: int,
    size: int,
    max_lines: int = 3,
    fill: str = "#34443d",
) -> None:
    face = _font(size)
    line = ""
    count = 0
    for word in text.split():
        trial = (line + " " + word).strip()
        if line and draw.textlength(trial, font=face) > width:
            draw.text((x, y), line, font=face, fill=fill)
            count += 1
            if count >= max_lines:
                return
            y += size + 5
            line = word
        else:
            line = trial
    if line:
        draw.text((x, y), line, font=face, fill=fill)


def _paint_catalog_gui(
    page: str,
    layout: FeedLayout,
    scroll_y: int,
    visible_items: Sequence[Product],
    current_item: Optional[Product],
    item_activity: Mapping[str, Any],
    reviews_open: bool,
    all_reviews: Sequence[str],
) -> Image.Image:
    canvas = Image.new("RGB", (GRID_SCREEN_WIDTH, GRID_SCREEN_HEIGHT), "#f4f3ed")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 18),
        "Field Goods" if page == "feed" else "Product detail",
        font=_font(28),
        fill="#20382d",
    )
    if page == "feed":
        boxes = {b.item_id: b for b in layout.screen_boxes(scroll_y, visible_only=True)}
        for item in visible_items:
            box = boxes.get(item.item_id)
            if box is None:
                continue
            w = box.right - box.left
            draw.rounded_rectangle(
                (box.left, box.top, box.right - 1, box.bottom - 1), 10, fill="white"
            )
            if item.poster:
                _paste_poster(canvas, item.poster, (box.left + 8, box.top + 7, w - 16, 116))
            elif item.presentation == "audio":
                draw.rounded_rectangle(
                    (box.left + 8, box.top + 7, box.right - 9, box.top + 123),
                    8,
                    fill="#eef6f3",
                )
                bars = (18, 34, 48, 28, 52, 36, 22, 42, 26)
                cx0 = box.left + (w - (len(bars) - 1) * 12) // 2
                cy = box.top + 65
                for b_idx, bh in enumerate(bars):
                    bx = cx0 + b_idx * 12
                    draw.line((bx, cy - bh // 2, bx, cy + bh // 2), fill="#17392a", width=3)
            else:
                _draw_wrapped(draw, item.description, box.left + 14, box.top + 22, w - 28, 19)
            draw.text((box.left + 12, box.top + 130), item.title, font=_font(20), fill="#17392a")
            draw.text((box.left + 12, box.top + 162), str(item.price), font=_font(16), fill="#34443d")
            badge = (
                f"{item.presentation.title()} - Playable"
                if item.presentation in ("video", "audio")
                else item.presentation.title()
            )
            draw.text((box.left + 12, box.top + 185), badge, font=_font(13), fill="#48594d")
    elif current_item is not None:
        if current_item.poster:
            _paste_poster(canvas, current_item.poster, (24, 65, 260, 152))
        draw.text((24, 232), current_item.title, font=_font(25), fill="#17392a")
        draw.text((24, 269), str(current_item.price), font=_font(19), fill="#34443d")
        _draw_wrapped(draw, current_item.description or current_item.category, 24, 302, 584, 17)
        flags = [
            f"{label}: {item_activity.get(key, False)}"
            for label, key in (
                ("Liked", "liked"),
                ("Saved", "saved"),
                ("InCart", "carted"),
                ("Purchased", "purchased"),
            )
        ]
        draw.text((24, 365), "    ".join(flags), font=_font(16), fill="#17392a")
        if reviews_open and all_reviews:
            _draw_wrapped(
                draw,
                "Reviews / " + " | ".join(all_reviews),
                24,
                407,
                590,
                16,
                max_lines=5,
            )
    return canvas


def _price_text(price: Any) -> str:
    if price is None or price == "":
        return "Price unavailable"
    text = str(price).strip()
    if text.startswith(("$", "¥", "€", "£")):
        return text
    try:
        return f"¥{float(price):g}"
    except (TypeError, ValueError):
        return f"¥{text}"


def _render_block_line(block: LayoutBlock, parts: Mapping[str, Any]) -> Optional[str]:
    kind = block.kind
    if kind == BLOCK_HERO:
        hero = parts.get("hero_index")
        return "Main product image" if hero is None else f"Main image: {int(hero) + 1}"
    if kind == BLOCK_PRICE:
        price = parts.get("price")
        return f"Price: {_price_text(price)}" if price not in (None, "") else None
    if kind == BLOCK_SKU:
        sku = parts.get("sku") or ()
        if not sku:
            return None
        return "Selected options: " + " ".join(f"{k} {v}" for k, v in sku)
    if kind == BLOCK_PARAMS:
        params = parts.get("parameters") or ()
        if not params:
            return None
        preview = " / ".join(f"{k} {v}" for k, v in params[:3])
        return f"Specifications entry: {preview} ({len(params)} entries)"
    if kind == BLOCK_REVIEW:
        reviews: Sequence[ReviewEntry] = parts.get("reviews") or ()
        if not reviews:
            return None
        first = reviews[0]
        return f'Review preview: {first.alias}: "{first.content}"'
    return None


def render_text_observation(
    *,
    dataset: str,
    page: str,
    step: int,
    scroll_y: int,
    max_scroll_y: int,
    visible_items: Sequence[Product],
    current_item: Optional[Product],
    item_activity: Mapping[str, Any],
    subpage: str,
    detail_scroll_y: int,
    detail_layout: Optional[PageLayout],
    hero_index: Optional[int],
    params_open: bool,
    sku_open: bool,
    sku_options: Sequence[Tuple[str, str]],
    reviews: Sequence[ReviewEntry],
    detail_action_counts: Sequence[Tuple[str, int]],
) -> str:
    if dataset == "catalog":
        rows = [
            {
                "item_id": i.item_id,
                "title": i.title,
                "description": i.description,
                "price": i.price,
                "presentation": i.presentation,
            }
            for i in (visible_items if page == "feed" else ([current_item] if current_item else []))
        ]
        payload: dict[str, Any] = {"page": page, "scroll_y": scroll_y, "items": rows}
        if page == "detail" and current_item is not None:
            payload["activity"] = dict(item_activity)
            payload["reviews"] = (
                [r.content for r in reviews] if subpage == SUBPAGE_COMMENT_LIST else []
            )
        return json.dumps(payload, ensure_ascii=False)

    if page == "feed":
        lines = [
            f"Feed (step {step}, scroll position {scroll_y}/{max_scroll_y}). Currently visible items:"
        ]
        for idx, item in enumerate(visible_items, 1):
            lines.append(
                f'{idx}. "{item.title}" {_price_text(item.price)} ({top_category(item.category)})'
            )
        return "\n".join(lines)

    assert current_item is not None
    header_label = "Product review list" if subpage == SUBPAGE_COMMENT_LIST else "Product page"
    facts = [f'Item: "{current_item.title}"']
    if current_item.price not in (None, ""):
        facts.append(_price_text(current_item.price))
    if current_item.category:
        facts.append(f"Category: {top_category(current_item.category)}")
    lines = [f"{header_label} (step {step})", "  ".join(facts)]

    if subpage == SUBPAGE_COMMENT_LIST:
        if reviews:
            lines.append("Currently visible reviews:")
            lines.extend(f'- {r.alias}: "{r.content}"' for r in reviews)
        else:
            lines.append("Review list (no structured reviews)")
    else:
        if detail_layout and detail_layout.total_height:
            vp = detail_layout.viewport_height
            pos = detail_scroll_y / vp + 1
            total_vp = max(1.0, detail_layout.total_height / vp)
            below = max(0.0, total_vp - pos)
            lines.append(
                f"Page position: {pos:.1f} of {total_vp:.1f} viewports ({below:.1f} below)"
            )
        if detail_layout:
            parts = {
                "price": current_item.price,
                "hero_index": hero_index,
                "parameters": current_item.parameters,
                "sku": sku_options,
                "reviews": reviews,
            }
            rendered_blocks = [
                line
                for b in detail_layout.visible_blocks(detail_scroll_y)
                if (line := _render_block_line(b, parts)) is not None
            ]
            if rendered_blocks:
                lines.extend(["", "Visible in the current viewport:"])
                lines.extend(f"- {line}" for line in rendered_blocks)

        if params_open:
            lines.append("")
            if current_item.parameters:
                lines.append(f"Specifications panel (open, {len(current_item.parameters)} entries):")
                lines.extend(f"- {k}: {v}" for k, v in current_item.parameters)
            else:
                lines.append("Specifications panel: open (no structured specification text)")

        if sku_open:
            lines.append("")
            if sku_options:
                lines.append("Options panel (open):")
                lines.extend(f"- {k}: {v}" for k, v in sku_options)
            else:
                lines.append("Options panel: open (no structured option text)")
        elif sku_options:
            lines.append("Selected options: " + "; ".join(f"{k}: {v}" for k, v in sku_options))

        flags = [
            name
            for name, active in (
                ("Liked", item_activity.get("liked")),
                ("Saved", item_activity.get("saved")),
                ("Added to cart", item_activity.get("carted")),
                ("Purchased", item_activity.get("purchased")),
            )
            if active
        ]
        if flags:
            lines.append("Product status: " + ", ".join(flags))

    if detail_action_counts:
        summary = ", ".join(
            ACTION_LABELS.get(act, act) if cnt == 1 else f"{ACTION_LABELS.get(act, act)}×{cnt}"
            for act, cnt in detail_action_counts
        )
        lines.append(f"Actions already taken on this item: {summary}")
    return "\n".join(lines)


class ObservationRenderer:
    """Render the current page as text, images, or both."""

    def __init__(self, image_store: Optional[ImageStore] = None) -> None:
        self.image_store = image_store
        self._documents: dict[Any, VerticalImage] = {}

    def bind(self, image_root: Optional[Path]) -> None:
        self._documents = {}
        if self.image_store is None and image_root is not None:
            self.image_store = ImageStore(image_root)

    def _doc(self, ref: str | tuple[str, ...], meta: Mapping[str, Any] | None = None) -> VerticalImage:
        if self.image_store is None:
            self.image_store = ImageStore()
        if ref not in self._documents:
            self._documents[ref] = self.image_store.document(ref, meta=meta)
        return self._documents[ref]

    def measure_detail_layout(self, product: Product) -> Optional[PageLayout]:
        views = product.detail_views or {}
        long_ref = views.get("long") or views.get("first")
        if not long_ref:
            return None
        meta = views.get("capture_meta")
        if isinstance(meta, Mapping) and meta.get("image_width") and meta.get("image_height"):
            return Capture(long_ref, int(meta["image_width"]), int(meta["image_height"])).page_layout()
        doc = self._doc(long_ref, meta=meta if isinstance(meta, Mapping) else None)
        return Capture(long_ref, doc.width, doc.height).page_layout()

    def render_logged_image(
        self,
        *,
        page: str,
        feed_geometry: Mapping[str, Any],
        scroll_y: int,
        current_item: Optional[Product],
        subpage: str,
        detail_scroll_y: int,
        params_open: bool,
        sku_open: bool,
        step_gui_image: str | tuple[str, ...] = "",
    ) -> Image.Image:
        if page == "feed":
            ref = feed_geometry.get("feed_image_ref")
            doc = self._doc(ref)
            sw = int(feed_geometry.get("screen_width", LOGGED_SCREEN_WIDTH))
            sh = int(feed_geometry.get("screen_height", LOGGED_SCREEN_HEIGHT))
            top = round(float(feed_geometry.get("chrome_top", LOGGED_CHROME_TOP)))
            bottom = round(float(feed_geometry.get("chrome_bottom", LOGGED_CHROME_BOTTOM)))
            content_h = sh - top - bottom
            offset = min(max(0, int(scroll_y)), max(0, doc.height - content_h))
            screen = Image.new("RGB", (sw, sh), "white")
            screen.paste(doc.crop((0, offset, min(sw, doc.width), offset + content_h)), (0, top))
            return screen

        assert current_item is not None
        views = current_item.detail_views or {}
        meta = views.get("capture_meta")
        sw = int(feed_geometry.get("screen_width", LOGGED_SCREEN_WIDTH))
        sh = int(feed_geometry.get("screen_height", LOGGED_SCREEN_HEIGHT))
        if params_open and views.get("params"):
            doc = self._doc(views["params"])
            return doc.crop((0, 0, min(sw, doc.width), min(sh, doc.height)))
        if subpage == SUBPAGE_COMMENT_LIST and views.get("reviews"):
            doc = self._doc(views["reviews"])
            return doc.crop((0, 0, min(sw, doc.width), min(sh, doc.height)))
        if int(detail_scroll_y) <= 0 and views.get("first"):
            doc = self._doc(views["first"])
            return doc.crop((0, 0, min(sw, doc.width), min(sh, doc.height)))
        long_ref = views.get("long") or step_gui_image or views.get("first")
        doc = self._doc(long_ref, meta=meta if isinstance(meta, Mapping) else None)
        if int(feed_geometry.get("chrome_top", LOGGED_CHROME_TOP)) == 0:
            offset = min(max(0, int(detail_scroll_y)), max(0, doc.height - sh))
            return doc.crop((0, offset, min(sw, doc.width), offset + min(sh, doc.height)))
        capture = Capture(long_ref, doc.width, doc.height)
        return _composite_capture_screen(doc, capture, int(detail_scroll_y))

    def render(
        self,
        *,
        modality: str,
        dataset: str,
        page: str,
        step: int,
        layout: FeedLayout,
        feed_geometry: Mapping[str, Any],
        scroll_y: int,
        visible_items: Sequence[Product],
        clickable_items: Sequence[Product],
        current_item: Optional[Product],
        item_activity: Mapping[str, Any],
        subpage: str,
        detail_scroll_y: int,
        detail_layout: Optional[PageLayout],
        hero_index: Optional[int],
        params_open: bool,
        sku_open: bool,
        sku_options: Sequence[Tuple[str, str]],
        reviews: Sequence[ReviewEntry],
        detail_action_counts: Sequence[Tuple[str, int]],
        step_gui_image: str | tuple[str, ...] = "",
    ) -> Observation:
        blocks: List[Block] = []
        if modality in ("gui", "multimodal"):
            if dataset == "catalog":
                img = _paint_catalog_gui(
                    page=page,
                    layout=layout,
                    scroll_y=scroll_y,
                    visible_items=visible_items,
                    current_item=current_item,
                    item_activity=item_activity,
                    reviews_open=(subpage == SUBPAGE_COMMENT_LIST),
                    all_reviews=[r.content for r in reviews],
                )
            else:
                img = self.render_logged_image(
                    page=page,
                    feed_geometry=feed_geometry,
                    scroll_y=scroll_y,
                    current_item=current_item,
                    subpage=subpage,
                    detail_scroll_y=detail_scroll_y,
                    params_open=params_open,
                    sku_open=sku_open,
                    step_gui_image=step_gui_image,
                )
            blocks.append(Block("image", png_data_url(img)))

        if modality in ("text", "multimodal"):
            text = render_text_observation(
                dataset=dataset,
                page=page,
                step=step,
                scroll_y=scroll_y,
                max_scroll_y=layout.max_scroll_y,
                visible_items=visible_items,
                current_item=current_item,
                item_activity=item_activity,
                subpage=subpage,
                detail_scroll_y=detail_scroll_y,
                detail_layout=detail_layout,
                hero_index=hero_index,
                params_open=params_open,
                sku_open=sku_open,
                sku_options=sku_options,
                reviews=reviews,
                detail_action_counts=detail_action_counts,
            )
            blocks.append(Block("text", text))

        if modality == "multimodal":
            media_items = (
                visible_items
                if page == "feed"
                else ([current_item] if current_item is not None else ())
            )
            for item in media_items:
                if item.video:
                    blocks.append(Block("video", str(item.video)))
                if item.audio:
                    blocks.append(Block("audio", str(item.audio)))

        vp_height = (
            (detail_layout.viewport_height if detail_layout else DETAIL_VIEWPORT_HEIGHT)
            if page == "detail"
            else int(round(layout.viewport_height))
        )
        active_scroll = detail_scroll_y if page == "detail" else scroll_y
        active_max_scroll = (
            (detail_layout.max_scroll_y if detail_layout else 0)
            if page == "detail"
            else layout.max_scroll_y
        )
        state_meta: dict[str, Any] = {
            "screen_type": page,
            "scroll_y": int(active_scroll),
            "feed_scroll_y": int(scroll_y),
            "max_scroll_y": int(active_max_scroll),
            "viewport_height": int(vp_height),
            "viewport_number": round(active_scroll / vp_height + 1, 4) if vp_height else 1.0,
            "visible_item_ids": [p.item_id for p in visible_items],
            "clickable_item_ids": [p.item_id for p in clickable_items],
            "current_item_id": current_item.item_id if current_item else None,
            "subpage": subpage if page == "detail" else None,
        }
        return Observation(page=page, content=tuple(blocks), step=step, state=state_meta)

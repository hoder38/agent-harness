"""LINE group bot sender icon (§4b/§10e): once a day a person's picture from the news list becomes the `sender.iconUrl`
of the bot's replies.

Pick: items of the last `window_h` hours tagged with a `news.topics` person (安芝儇) or from the optional `feeds`,
topic people first, then the most reported event; none usable → yesterday's icon stays. The feeds carry no pictures, so the article page's
og:image is fetched (through the open egress port 4751: any public host, no allowlist entry per outlet), cropped to a square biased to the upper part (faces) and stored under
files_root/line-group/sender/. LINE fetches it from /line/media/icon-<version>.jpg (routes/line.py; nginx forwards only /line/media/).
"""
import asyncio
import hashlib
import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx

from . import db, media, news, state
from .settings import get_settings

log = logging.getLogger(__name__)
KEY = "line:sender_icon"
SIZE = 512
_OG = re.compile(r"""<meta[^>]+property=["']og:image["'][^>]*>""", re.I)
_CONTENT = re.compile(r"""content=["']([^"']+)["']""", re.I)


def cfg() -> dict[str, Any]:
    return news.cfg().get("sender_icon") or {}


def directory() -> Path:
    return media.files_root() / "line-group" / "sender"


def og_image(page: str) -> str | None:
    m = _OG.search(page)
    c = m and _CONTENT.search(m.group(0))
    url = c.group(1).replace("&amp;", "&") if c else ""
    return url if url.startswith("https://") else None


def full_jpeg(data: bytes, max_side: int = 2048) -> bytes:
    """The uncropped picture as a JPEG LINE can show (≤ 10 MB), EXIF dropped."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def square_jpeg(data: bytes, size: int = SIZE, zoom: float = 1.0, focus: tuple[float, float] = (0.5, 0.4)) -> bytes:
    """Square JPEG: the widest square, anchored 30% from the top, then `zoom`× closer around `focus` (fractions of that
    square; no face detection, so a fixed point where faces usually are). EXIF dropped."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    side = min(img.size)
    left = (img.width - side) // 2
    top = int((img.height - side) * 0.3)
    if zoom > 1:
        inner = int(side / zoom)
        left += min(max(int(side * focus[0]) - inner // 2, 0), side - inner)
        top += min(max(int(side * focus[1]) - inner // 2, 0), side - inner)
        side = inner
    img = img.crop((left, top, left + side, top + side)).resize((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


async def candidates(limit: int, hours: int) -> list[dict[str, Any]]:
    c = cfg()
    async with db.get_pool().connection() as conn:
        cur = await conn.execute(
            """SELECT n.url, n.title, n.topics,
                      (SELECT count(DISTINCT feed) FROM news_items x WHERE x.cluster_id = n.cluster_id) AS reports
               FROM news_items n
               WHERE n.published_at > now() - make_interval(hours => %s)
                 AND (n.feed = ANY(%s) OR cardinality(n.topics) > 0)
               ORDER BY (cardinality(n.topics) > 0) DESC, reports DESC, n.published_at DESC LIMIT %s""",
            (hours, list(c.get("feeds") or []), limit))
        return await cur.fetchall()


def _open_client() -> httpx.AsyncClient:
    """Any public host through the open squid port (private/LAN/metadata addresses are refused there), so a new
    outlet needs no allowlist entry."""
    return httpx.AsyncClient(proxy=get_settings().fetch_proxy, timeout=20, follow_redirects=True,
                             headers={"User-Agent": "Mozilla/5.0 (agent-harness sender icon)"})


async def _get(client: httpx.AsyncClient, url: str, limit: int, kind: str) -> bytes:
    """Body of `url`, at most `limit` bytes, whose Content-Type starts with `kind`."""
    async with client.stream("GET", url) as r:
        r.raise_for_status()
        if not r.headers.get("content-type", "").lower().startswith(kind):
            raise ValueError("unexpected content type")
        body = b""
        async for chunk in r.aiter_bytes():
            body += chunk
            if len(body) > limit:
                raise ValueError("too large")
        return body


async def refresh() -> dict[str, Any] | None:
    """Pick today's picture and publish it; None when no candidate had a usable picture (the old icon stays)."""
    r = state.get_redis()
    cur = json.loads(await r.get(KEY) or "{}")
    c = cfg()
    pool = [i for i in await candidates(int(c.get("tries", 12)), int(c.get("window_h", 24))) if i["url"] != cur.get("url")]
    meta = await _publish(r, cur, pool)
    if not meta:
        log.info("sender icon: no usable picture today, keeping %s", cur.get("version"))
    return meta


async def set_from_url(url: str) -> dict[str, Any] | None:
    """Owner-chosen article (its og:image) as the icon, until the next day's pick replaces it."""
    r = state.get_redis()
    return await _publish(r, json.loads(await r.get(KEY) or "{}"), [{"url": url, "title": url, "topics": []}])


async def _publish(r, cur: dict[str, Any], pool: list[dict[str, Any]]) -> dict[str, Any] | None:
    async with _open_client() as client:
        return await _publish_from(client, r, cur, pool)


async def _publish_from(client: httpx.AsyncClient, r, cur: dict[str, Any], pool: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in pool:
        try:
            img = og_image((await _get(client, item["url"], 3_000_000, "text/html")).decode("utf-8", "replace"))
            if not img:
                continue
            raw = await _get(client, img, 8_000_000, "image/")
            jpg = await asyncio.to_thread(square_jpeg, raw, SIZE, float(cfg().get("zoom", 2)),
                                          tuple(cfg().get("focus") or (0.45, 0.4)))
            full = await asyncio.to_thread(full_jpeg, raw)
        except Exception as e:  # noqa: BLE001 - a bad article just tries the next one
            log.info("sender icon: %s skipped: %s", item["url"], type(e).__name__)
            continue
        version = hashlib.sha1(jpg).hexdigest()[:16]
        d = directory()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{version}.jpg").write_bytes(jpg)
        (d / f"{version}-full.jpg").write_bytes(full)
        for old in d.glob("*.jpg"):
            if not old.stem.startswith((version, cur.get("version") or version)):
                old.unlink(missing_ok=True)
        meta = {"version": version, "url": item["url"], "title": item["title"], "topics": item["topics"],
                "at": time.time()}
        await r.set(KEY, json.dumps(meta, ensure_ascii=False))
        log.info("sender icon: %s (%s)", item["title"], version)
        return meta
    return None


async def sender_icon_cron(ctx: dict[str, Any]) -> None:
    if cfg().get("enabled"):
        await refresh()


async def sender(base_url: str) -> dict[str, str] | None:
    """The `sender` object for LINE messages, or None while there is no icon (or the feature is off)."""
    if not cfg().get("enabled"):
        return None
    meta = json.loads(await state.get_redis().get(KEY) or "{}")
    if not meta.get("version") or not (directory() / f"{meta['version']}.jpg").is_file():
        return None
    return {"iconUrl": f"{base_url.rstrip('/')}/line/media/icon-{meta['version']}.jpg"}


# Asking about the bot's own picture: 「你的頭像是誰」「那張大頭貼的原圖」「你用的照片」
_ASK = re.compile(r"頭像|大頭貼|頭貼|大頭照|(?:你|妳|您|助理|機器人|bot)[的用]*(?:那張|這張|哪張)?(?:照片|相片|圖片|圖)", re.I)


async def about(question: str, base_url: str) -> tuple[str, list[dict[str, Any]]] | None:
    """(text, [LINE image message]) with the uncropped picture when the question is about the icon, else None."""
    if not cfg().get("enabled") or not _ASK.search(question):
        return None
    meta = json.loads(await state.get_redis().get(KEY) or "{}")
    v = meta.get("version")
    if not v or icon_path(v, full=True) is None:
        return None
    url = f"{base_url.rstrip('/')}/line/media/icon-{v}.jpg?full=1"
    text = "這是我的照片。"
    return text, [{"type": "image", "originalContentUrl": url, "previewImageUrl": url + "&p=1"}]


def icon_path(version: str, full: bool = False) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{16}", version):
        return None
    p = directory() / f"{version}{'-full' if full else ''}.jpg"
    return p if p.is_file() else None

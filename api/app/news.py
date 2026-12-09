"""News list (§10e): RSS/Atom feeds polled on a timer, kept for `news.retention_days`, searched by the grounded graph.

Feeds come through the strict egress proxy (their domains are in config/egress-allowlist.txt). Each item is stored
once per canonical URL with a title embedding; an item whose title is close to one from the last few days
(`cluster_threshold`) joins that item's cluster, so one event reported by several outlets is cited once.
Topics (`news.topics`) are tagged by alias match on title and summary; questions naming a topic are answered from
the news list only (no web search).
"""
import html
import logging
import re
import time
import urllib.parse as up
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from . import config, db, state

log = logging.getLogger(__name__)
TZ = ZoneInfo("Asia/Taipei")
DIMS = 1024  # same embedding model as the RAG chunks

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS news_items (
    id           BIGSERIAL PRIMARY KEY,
    url          TEXT NOT NULL UNIQUE,     -- canonical (tracking parameters dropped)
    feed         TEXT NOT NULL,
    source       TEXT NOT NULL,            -- outlet shown to the user
    title        TEXT NOT NULL,
    summary      TEXT NOT NULL DEFAULT '',
    published_at TIMESTAMPTZ NOT NULL,     -- fetched_at when the feed gives no usable date
    fetched_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    cluster_id   BIGINT,
    topics       TEXT[] NOT NULL DEFAULT '{{}}',
    embedding    vector({DIMS})
);
CREATE INDEX IF NOT EXISTS news_items_published ON news_items (published_at DESC);
CREATE INDEX IF NOT EXISTS news_items_topics ON news_items USING gin (topics);
CREATE INDEX IF NOT EXISTS news_items_hnsw ON news_items USING hnsw (embedding vector_cosine_ops);
"""

_ATOM = "{http://www.w3.org/2005/Atom}"
_RSS1 = "{http://purl.org/rss/1.0/}"
_DC = "{http://purl.org/dc/elements/1.1/}"
_TRACKING = re.compile(r"^(utm_|fbclid$|gclid$|ocid$|from$|ref$|cmp$)", re.I)
_LOCAL_DT = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})[ T]+(\d{1,2}):(\d{2})(?::(\d{2}))?$")


def cfg() -> dict[str, Any]:
    return config.policy().get("news") or {}


def clean(s: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s or ""))).strip()


def canonical_url(url: str) -> str:
    p = up.urlsplit(url.strip())
    q = [(k, v) for k, v in up.parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)]
    host = p.netloc.lower().removeprefix("www.")
    return up.urlunsplit((p.scheme.lower() or "https", host, p.path.rstrip("/") or "/", up.urlencode(q), ""))


def parse_date(s: str | None, now: datetime) -> datetime | None:
    """RFC 822, ISO 8601, or iThome's `2026-12-09  11:12:50` (Taipei). None for missing, unparseable or pre-2000
    dates (udn sends 1970-01-01); a future date is clamped to `now`."""
    s = (s or "").strip()
    if not s:
        return None
    d: datetime | None = None
    if m := _LOCAL_DT.match(s):
        y, mo, da, h, mi, se = (int(x or 0) for x in m.groups())
        try:
            d = datetime(y, mo, da, h, mi, se, tzinfo=TZ)
        except ValueError:
            return None
    else:
        try:
            d = parsedate_to_datetime(s)
        except (TypeError, ValueError, IndexError):
            try:
                d = datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=TZ)
    if d.year < 2000:
        return None
    return min(d, now)


def _text(node: ET.Element, *tags: str) -> str:
    for t in tags:
        x = node.find(t)
        if x is not None:
            v = (x.text or "").strip() or (x.get("href") or "").strip()
            if v:
                return v
    return ""


def parse_feed(body: bytes | str, feed: str, now: datetime | None = None) -> list[dict[str, Any]]:
    """Items of an RSS 2.0, RSS 1.0 (RDF) or Atom feed: url, title, summary, source, published_at (None = undated)."""
    now = now or datetime.now(timezone.utc)
    root = ET.fromstring(body.encode() if isinstance(body, str) else body)
    nodes = root.findall(".//item") or root.findall(f".//{_RSS1}item") or root.findall(f".//{_ATOM}entry")
    out = []
    for n in nodes:
        title = clean(_text(n, "title", f"{_RSS1}title", f"{_ATOM}title"))
        link = _text(n, "link", f"{_RSS1}link", f"{_ATOM}link")
        if not title or not link.startswith(("http://", "https://")):
            continue
        source = feed
        if (src := n.find("source")) is not None and (src.text or "").strip():
            source = src.text.strip()           # Google News: the outlet, also appended to the title
            title = re.sub(r"\s+-\s+" + re.escape(source) + r"$", "", title)
        out.append({
            "url": canonical_url(link), "title": title[:300], "source": source, "feed": feed,
            "summary": clean(_text(n, "description", f"{_RSS1}description", f"{_ATOM}summary", f"{_ATOM}content"))[:500],
            "published_at": parse_date(_text(n, "pubDate", f"{_DC}date", f"{_ATOM}published", f"{_ATOM}updated"), now),
        })
    return out


def topics_of(text: str, topics: list[dict[str, Any]] | None = None) -> list[str]:
    low = text.lower()
    return [str(t["name"]) for t in (cfg().get("topics") if topics is None else topics) or []
            if any(str(a).lower() in low for a in [t["name"], *(t.get("aliases") or [])])]


# ---------------------------------------------------------------- ingest
_client: httpx.AsyncClient | None = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:   # trust_env: HTTP(S)_PROXY = the strict allowlist squid
        _client = httpx.AsyncClient(trust_env=True, timeout=20, follow_redirects=True,
                                    headers={"User-Agent": "Mozilla/5.0 (agent-harness news)"})
    return _client


async def fetch_feed(feed: dict[str, Any], meta: dict[str, str]) -> tuple[bytes | None, dict[str, str]]:
    """(body, new meta); body None when not modified. ETag / Last-Modified make unchanged feeds nearly free."""
    headers = {}
    if meta.get("etag"):
        headers["If-None-Match"] = meta["etag"]
    if meta.get("modified"):
        headers["If-Modified-Since"] = meta["modified"]
    r = await _http().get(feed["url"], headers=headers)
    if r.status_code == 304:
        return None, meta
    r.raise_for_status()
    return r.content, {"etag": r.headers.get("etag", ""), "modified": r.headers.get("last-modified", "")}


async def _cluster_of(conn: Any, vec: str, threshold: float, days: int) -> int | None:
    cur = await conn.execute(
        """SELECT cluster_id, 1 - (embedding <=> %s::vector) AS sim FROM news_items
           WHERE published_at > now() - make_interval(days => %s) AND embedding IS NOT NULL
           ORDER BY embedding <=> %s::vector LIMIT 1""", (vec, days, vec))
    row = await cur.fetchone()
    return row["cluster_id"] if row and row["sim"] >= threshold else None


async def store_items(items: list[dict[str, Any]], now: datetime) -> int:
    """Insert the items not stored yet (by URL); returns how many were new."""
    from .rag.embed import embed
    from .rag.store import vec

    c = cfg()
    keep = now - timedelta(days=int(c.get("retention_days", 7)))
    items = [i for i in items if (i["published_at"] or now) >= keep]
    if not items:
        return 0
    async with db.get_pool().connection() as conn:
        cur = await conn.execute("SELECT url FROM news_items WHERE url = ANY(%s)", ([i["url"] for i in items],))
        have = {r["url"] for r in await cur.fetchall()}
    seen: set[str] = set()
    new = [i for i in items if i["url"] not in have and not (i["url"] in seen or seen.add(i["url"]))]
    if not new:
        return 0
    vecs = await embed([f"{i['title']}\n{i['summary'][:200]}" for i in new])
    threshold = float(c.get("cluster_threshold", 0.82))
    days = int(c.get("cluster_days", 3))
    n = 0
    async with db.get_pool().connection() as conn:
        for item, v in zip(new, vecs):
            sv = vec(v)
            cluster = await _cluster_of(conn, sv, threshold, days)
            cur = await conn.execute(
                """INSERT INTO news_items (url, feed, source, title, summary, published_at, fetched_at, cluster_id,
                                           topics, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) ON CONFLICT (url) DO NOTHING RETURNING id""",
                (item["url"], item["feed"], item["source"], item["title"], item["summary"],
                 item["published_at"] or now, now, cluster, topics_of(f"{item['title']} {item['summary']}"), sv))
            row = await cur.fetchone()
            if row and cluster is None:
                await conn.execute("UPDATE news_items SET cluster_id = id WHERE id = %s", (row["id"],))
            n += bool(row)
    return n


async def ingest(now: datetime | None = None, *, force: bool = False) -> dict[str, Any]:
    """Poll the feeds that are due (`every_min`); returns {feed: new items | error}."""
    now = now or datetime.now(timezone.utc)
    r = state.get_redis()
    report: dict[str, Any] = {}
    for feed in cfg().get("feeds") or []:
        name = str(feed["name"])
        key = f"news:feed:{name}"
        meta = {k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
                for k, v in (await r.hgetall(key)).items()}
        every = float(feed.get("every_min", 30)) * 60
        if not force and now.timestamp() - float(meta.get("last", 0)) < every - 90:
            continue
        await r.hset(key, mapping={"last": str(now.timestamp())})
        try:
            body, meta2 = await fetch_feed(feed, meta)
            if body is None:
                report[name] = 0
                continue
            report[name] = await store_items(parse_feed(body, name, now), now)
            await r.hset(key, mapping={"etag": meta2["etag"], "modified": meta2["modified"], "error": ""})
        except Exception as e:  # noqa: BLE001 - one broken feed never stops the others
            log.warning("news feed %s failed: %s", name, e)
            report[name] = f"error: {type(e).__name__}"
            await r.hset(key, mapping={"error": f"{type(e).__name__}: {e}"[:300]})
    return report


async def cleanup(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    keep = now - timedelta(days=int(cfg().get("retention_days", 7)))
    async with db.get_pool().connection() as conn:
        cur = await conn.execute("DELETE FROM news_items WHERE published_at < %s", (keep,))
        return cur.rowcount or 0


async def news_cron(ctx: dict[str, Any]) -> None:
    if not cfg().get("enabled"):
        return
    report = await ingest()
    if report:
        log.info("news ingest %s", report)
    if time.gmtime().tm_min < 5:   # hourly
        if n := await cleanup():
            log.info("news cleanup removed %s items", n)


# ---------------------------------------------------------------- search
async def search(query: str, *, topic: str | None = None, days: int | None = None,
                 k: int | None = None) -> list[dict[str, Any]]:
    """Recent news for a question: vector candidates (only `topic`'s items when given) → reranker → one item per
    cluster. Each hit: url, title, summary, source, published_at, score, outlets (how many items its cluster has)."""
    from .rag.embed import embed, rerank
    from .rag.store import vec

    sc = cfg().get("search") or {}
    days = int(days or cfg().get("retention_days", 7))
    k = int(k or sc.get("top_k", 5))
    qv = vec((await embed([query], query=True))[0])
    where, args = "published_at > now() - make_interval(days => %s)", [days]
    if topic:
        where += " AND %s = ANY(topics)"
        args.append(topic)
    async with db.get_pool().connection() as conn:
        cur = await conn.execute(
            f"""SELECT n.id, n.url, n.title, n.summary, n.source, n.published_at, n.cluster_id,
                       (SELECT count(*) FROM news_items c WHERE c.cluster_id = n.cluster_id) AS outlets
                FROM news_items n WHERE {where} ORDER BY n.embedding <=> %s::vector LIMIT %s""",
            (*args, qv, int(sc.get("candidates", 30))))
        rows = await cur.fetchall()
    if not rows:
        return []
    scores = await rerank(query, [f"{r['title']}\n{r['summary']}" for r in rows])
    for i, r in enumerate(rows):
        r["score"] = scores[i] if scores else 1.0 - i / len(rows)
    floor = 0.0 if topic else float(sc.get("min_score", 0.3))
    best: dict[int, dict[str, Any]] = {}
    for r in sorted(rows, key=lambda r: -r["score"]):
        if r["score"] >= floor and r["cluster_id"] not in best:
            best[r["cluster_id"]] = r
    hits = list(best.values())[:k]
    if topic:   # about a person: newest first
        hits.sort(key=lambda r: r["published_at"], reverse=True)
    return hits

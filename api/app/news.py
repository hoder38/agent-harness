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
# Time words that make a question about recent news (owner, 2026-12-09: 今日 昨日 最近 這週 all count).
_TODAY = re.compile(r"今日|今天|今早|今晨|今晚|最新|剛剛|剛才|即時")
_YESTERDAY = re.compile(r"昨日|昨天|昨晚")
_WEEK = re.compile(r"最近|近期|近日|這幾天|這陣子|[這本今]週|[這本今]周|這禮拜|本星期|這星期|一週|一周|七天|7天")
_DATE = re.compile(r"(?:(\d{4})\s*[年/.-]\s*)?(\d{1,2})\s*[月/.-]\s*(\d{1,2})\s*[日號号]?")
# Words that say "news" without naming a subject; what is left after them is the subject.
_FILLER = re.compile(
    r"新聞|頭條|頭版|要聞|大事|消息|報導|報道|時事|重點|焦點|發生|什麼事|有什麼|有哪些|什麼|哪些|怎麼樣|怎麼了|怎麼回事|"
    r"怎麼|怎樣|如何|情況|狀況|事情|事件|近況|動態|現在|目前|在幹嘛|在做|"
    r"整理|告訴我|說說|講講|一下|介紹|看看|請問|請|幫我|關於|有關|的|了|嗎|呢|吧|啊|呀|喔|有|是|跟|和|與|及|"
    r"[,，.。!！?？:：、~～\s]")


def window(text: str, now: datetime | None = None) -> tuple[datetime, datetime] | None:
    """The time span a question asks about (Taipei days): 今日 → today (at least the last 12 h), 昨日 → yesterday,
    最近/這週 → the last 7 days, a date (12/7, 12月7日) → that day. None when it names no time."""
    now = now or datetime.now(TZ)
    today = now.astimezone(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    if _YESTERDAY.search(text):
        return today - timedelta(days=1), today
    if _TODAY.search(text):
        return min(today, now - timedelta(hours=12)), now
    if _WEEK.search(text):
        return now - timedelta(days=7), now
    if m := _DATE.search(text):
        try:
            d = today.replace(year=int(m.group(1) or today.year), month=int(m.group(2)), day=int(m.group(3)))
        except ValueError:
            return None
        if timedelta(0) <= today - d <= timedelta(days=int(cfg().get("retention_days", 7))):
            return d, d + timedelta(days=1)
    return None


def subject(text: str) -> str:
    """The question without time words, dates and news fillers: '' for 「今天新聞頭條有什麼」, 台股 for 「今天股市如何」,
    黃國昌 for 「黃國昌發生什麼事」."""
    for rx in (_DATE, _TODAY, _YESTERDAY, _WEEK, _FILLER):
        text = rx.sub(" ", text)
    # Taiwan unless named otherwise (as the search planner assumes): the reranker does not match 股市 with 台股.
    # Only when the market is the whole subject: 「台積電股價」 stays a company question.
    if re.fullmatch(r"\s*(?:股市|股票|股價|大盤|加權指數)\s*", text):
        text = "台股"
    return re.sub(r"\s+", " ", text).strip()


# One outlet per publisher: Google News names it, the other feeds by their prefix (ltn_politics → ltn).
_OUTLET = "CASE WHEN c.feed LIKE 'gnews%%' THEN c.source ELSE split_part(c.feed, '_', 1) END"
_COLS = """n.id, n.url, n.title, n.summary, n.source, n.published_at, n.cluster_id,
           (SELECT count(DISTINCT {o}) FROM news_items c WHERE c.cluster_id = n.cluster_id) AS outlets""".format(o=_OUTLET)


async def search(query: str, *, topic: str | None = None, days: int | None = None,
                 k: int | None = None) -> list[dict[str, Any]]:
    """Recent news for a question. Each hit: url, title, summary, source, published_at, score, outlets (how many
    publishers reported its event), mode.
    - topic: that topic's items, newest first, no score floor.
    - a time word (今日/昨日/最近/這週/a date) and no subject left (「今天頭條」): headlines, the events of that span
      reported by the most publishers (mode `headlines`, score 1.0); a subject that is only a section name
      (`news.sections`, 「今天娛樂新聞」) the same within that section's feeds, today when no time is named.
    - otherwise the subject (the question without time and news words) by vector candidates → reranker → one item
      per cluster within the span. With fewer than `skip_web_min` hits scoring ≥ `skip_web_score` (the graph would
      search the web), items naming the subject are added after the strong ones (mode `keyword`): in the title
      `keyword_score`, only in the summary `keyword_summary_score` (a person named in passing)."""
    sc = cfg().get("search") or {}
    k = int(k or sc.get("top_k", 5))
    span = None if topic else window(query)
    if span is None:
        span = (datetime.now(TZ) - timedelta(days=int(days or cfg().get("retention_days", 7))), datetime.now(TZ))
        timed = False
    else:
        timed = True
    subj = query if topic else (subject(query) or ("" if timed else query))
    if not subj:
        return await _headlines(span, int(sc.get("headlines_k", 8)))
    if not topic and (feeds := section_feeds(subj)):   # 「今天娛樂新聞」: that section's headlines (today if no time)
        hk = int(sc.get("headlines_k", 8))
        today = not timed or bool(_TODAY.search(query))
        hits = await _headlines(span if timed else window("今天"), hk, feeds)
        if not hits and today:   # a slow section (趣聞: a few items a week): its latest, dates in the excerpts
            week = datetime.now(TZ) - timedelta(days=int(cfg().get("retention_days", 7)))
            hits = await _headlines((week, datetime.now(TZ)), hk, feeds)
        return hits
    hits = await _ranked(subj, span, topic, k, 0.0 if topic else float(sc.get("min_score", 0.3)))
    sure = float(sc.get("skip_web_score", 0.7))
    if not topic and sum(h["score"] >= sure for h in hits) < int(sc.get("skip_web_min", 2)):
        seen = {h["cluster_id"] for h in hits}
        kw = [h for h in await _keyword(subj, span, k, float(sc.get("keyword_score", 0.7)),
                                        float(sc.get("keyword_summary_score", 0.5))) if h["cluster_id"] not in seen]
        hits = sorted(hits + kw, key=lambda h: -h["score"])[:k]
    return hits


async def _rows(sql: str, args: tuple) -> list[dict[str, Any]]:
    async with db.get_pool().connection() as conn:
        cur = await conn.execute(sql, args)
        return await cur.fetchall()


def section_feeds(subj: str) -> list[str]:
    """The feeds of a news section when the subject is only its name (`news.sections`: 娛樂 → ltn_entertainment)."""
    for sec in cfg().get("sections") or []:
        if re.fullmatch(str(sec["words"]), subj.strip()):
            return [str(f) for f in sec["feeds"]]
    return []


async def _headlines(span: tuple[datetime, datetime], k: int,
                     feeds: list[str] | None = None) -> list[dict[str, Any]]:
    only = " AND n.feed = ANY(%s)" if feeds else ""
    rows = await _rows(
        f"""SELECT DISTINCT ON (n.cluster_id) {_COLS} FROM news_items n
            WHERE n.published_at >= %s AND n.published_at < %s{only} ORDER BY n.cluster_id, n.published_at""",
        (*span, feeds) if feeds else span)
    rows.sort(key=lambda r: (-r["outlets"], -r["published_at"].timestamp()))
    return [{**r, "score": 1.0, "mode": "headlines"} for r in rows[:k]]


async def _keyword(subj: str, span: tuple[datetime, datetime], k: int, score: float,
                   summary_score: float) -> list[dict[str, Any]]:
    words = [w for w in subj.split() if len(w) >= 2][:3]
    if not words:
        return []
    like = " AND ".join(["(n.title ILIKE %s OR n.summary ILIKE %s)"] * len(words))
    args = [x for w in words for x in (f"%{w}%", f"%{w}%")]
    rows = await _rows(
        f"""SELECT DISTINCT ON (n.cluster_id) {_COLS} FROM news_items n
            WHERE n.published_at >= %s AND n.published_at < %s AND {like}
            ORDER BY n.cluster_id, n.published_at""", (*span, *args))
    def in_title(r: dict[str, Any]) -> bool:
        return all(w.lower() in r["title"].lower() for w in words)

    rows.sort(key=lambda r: (not in_title(r), -r["outlets"], -r["published_at"].timestamp()))
    return [{**r, "score": score if in_title(r) else summary_score, "mode": "keyword"} for r in rows[:k]]


async def _ranked(subj: str, span: tuple[datetime, datetime], topic: str | None, k: int,
                  floor: float) -> list[dict[str, Any]]:
    from .rag.embed import embed, rerank
    from .rag.store import vec

    qv = vec((await embed([subj], query=True))[0])
    where, args = "n.published_at >= %s AND n.published_at < %s", [*span]
    if topic:
        where += " AND %s = ANY(n.topics)"
        args.append(topic)
    rows = await _rows(f"SELECT {_COLS} FROM news_items n WHERE {where} ORDER BY n.embedding <=> %s::vector LIMIT %s",
                       (*args, qv, int((cfg().get("search") or {}).get("candidates", 30))))
    if not rows:
        return []
    scores = await rerank(subj, [f"{r['title']}\n{r['summary']}" for r in rows])
    for i, r in enumerate(rows):
        r["score"] = scores[i] if scores else 1.0 - i / len(rows)
        r["mode"] = "topic" if topic else "search"
    best: dict[int, dict[str, Any]] = {}
    for r in sorted(rows, key=lambda r: -r["score"]):
        if r["score"] >= floor and r["cluster_id"] not in best:
            best[r["cluster_id"]] = r
    hits = list(best.values())[:k]
    if topic:   # about a person: newest first
        hits.sort(key=lambda r: r["published_at"], reverse=True)
    return hits

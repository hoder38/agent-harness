"""Web search backends, tried in order: Brave → Tavily → SerpApi (Google) → SearXNG.

Each API provider has a monthly cap in policy `search.providers.<name>.monthly_limit` (Brave 800, Tavily 900,
SerpApi 250). Calls are counted in Redis `<name>:calls:YYYY-MM` (Asia/Taipei month, so every cap restarts on the
1st). A provider is skipped when it has no key, its cap is used up, or it is cooling down after a quota/rate-limit
answer; on any error the next provider is tried. SearXNG (local metasearch, engines reached through the strict
egress proxy) is the last resort and has no cap. Every hit carries `provider` so callers know which one answered.

Results are cached across turns for `search.cache_ttl_s` (4 h) under the normalised query, so a repeated question
costs no API call and sends nothing to the SearXNG engines (fewer IP blocks).
"""
import asyncio
import hashlib
import json
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from .. import config, state
from ..settings import get_settings
from .authority import domain_of
from .web import BRAVE_URL, _clean, check_url

TZ = ZoneInfo("Asia/Taipei")
QUOTA_TTL_S = 40 * 86400
TAVILY_URL = "https://api.tavily.com/search"
SERPAPI_URL = "https://serpapi.com/search.json"
PROVIDERS = ("brave", "tavily", "serpapi")
_DEFAULT_LIMITS = {"brave": 800, "tavily": 900, "serpapi": 250}
_DEFAULT_TIMEOUTS = {"brave": 6.0, "tavily": 8.0, "serpapi": 10.0}
_FRESH_WORD = {"pd": "day", "pw": "week", "pm": "month", "py": "year"}
_FRESH_TBS = {"pd": "qdr:d", "pw": "qdr:w", "pm": "qdr:m", "py": "qdr:y"}
_TAVILY_COUNTRY = {"TW": "taiwan"}
_clients: dict[int, httpx.AsyncClient] = {}


def _cfg() -> dict:
    return config.policy().get("search") or {}


def _pcfg(name: str) -> dict:
    return (_cfg().get("providers") or {}).get(name) or {}


def monthly_limit(name: str) -> int:
    return int(_pcfg(name).get("monthly_limit", _DEFAULT_LIMITS[name]))


def _timeout(name: str) -> float:
    return float(_pcfg(name).get("timeout_s", _DEFAULT_TIMEOUTS[name]))


def _key(name: str) -> str:
    s = get_settings()
    return {"brave": s.brave_api_key, "tavily": s.tavily_api_key, "serpapi": s.serpapi_api_key}[name]


def quota_key(name: str, now: datetime | None = None) -> str:
    return f"{name}:calls:" + (now or datetime.now(TZ)).strftime("%Y-%m")


def _cooldown_key(name: str) -> str:
    return f"{name}:cooldown"


def available() -> bool:
    return bool(get_settings().searxng_url or any(_key(n) for n in PROVIDERS))


def _cache_key(query: str, params: dict[str, Any], count: int, freshness: str | None) -> str:
    norm = re.sub(r"\s+", " ", query).strip().casefold()
    raw = json.dumps([norm, params, count, freshness], sort_keys=True, ensure_ascii=False)
    return "search:cache:" + hashlib.sha1(raw.encode()).hexdigest()


async def _take(name: str) -> bool:
    """Reserve one call for this month; False when the cap is used up or the provider is cooling down."""
    r = state.get_redis()
    if await r.exists(_cooldown_key(name)):
        return False
    key = quota_key(name)
    n = await r.incr(key)
    if n == 1:
        await r.expire(key, QUOTA_TTL_S)
    if n > monthly_limit(name):
        await r.decr(key)
        return False
    return True


async def _refund(name: str) -> None:
    await state.get_redis().decr(quota_key(name))


async def used(name: str) -> int:
    return int(await state.get_redis().get(quota_key(name)) or 0)


def _hit(url: str, title: Any, snippet: Any, age: Any, provider: str) -> dict[str, Any]:
    return {"url": url, "title": _clean(title), "snippet": _clean(snippet), "domain": domain_of(url),
            "age": age or None, "provider": provider}


def _out(provider: str) -> dict[str, Any]:
    # charged: the provider counted the call; cooldown_s: stop asking it for a while (quota or rate limit)
    return {"hits": [], "error": None, "provider": provider, "charged": True, "cooldown_s": 0}


async def _brave(query: str, params: dict[str, Any], count: int, freshness: str | None) -> dict[str, Any]:
    out = _out("brave")
    p = {"q": query[:400], "count": count, **params, **({"freshness": freshness} if freshness else {})}
    try:
        async with httpx.AsyncClient(timeout=_timeout("brave")) as client:  # trust_env → strict egress proxy
            r = await client.get(BRAVE_URL, params=p, headers={"X-Subscription-Token": _key("brave"),
                                                               "Accept": "application/json"})
    except httpx.HTTPError as e:
        return {**out, "error": f"search failed: {type(e).__name__}", "charged": False}
    if r.status_code != 200:
        cool = {402: 3600, 429: 60}.get(r.status_code, 0)  # 429 is often the per-second limit
        return {**out, "error": "search rate limit reached" if r.status_code == 429 else
                f"search failed: HTTP {r.status_code}", "charged": False, "cooldown_s": cool}
    for item in ((r.json().get("web") or {}).get("results") or [])[:count]:
        url = item.get("url") or ""
        if not check_url(url):
            out["hits"].append(_hit(url, item.get("title"), item.get("description"),
                                    item.get("page_age") or item.get("age"), "brave"))
    return out


async def _tavily(query: str, params: dict[str, Any], count: int, freshness: str | None) -> dict[str, Any]:
    out = _out("tavily")
    body: dict[str, Any] = {"query": query[:400], "max_results": count, "search_depth": "basic",
                            "topic": "general", "include_published_date": True}
    if country := _TAVILY_COUNTRY.get(str(params.get("country") or "")):
        body["country"] = country
    if freshness in _FRESH_WORD:
        body["time_range"] = _FRESH_WORD[freshness]
    try:
        async with httpx.AsyncClient(timeout=_timeout("tavily")) as client:
            r = await client.post(TAVILY_URL, json=body, headers={"Authorization": f"Bearer {_key('tavily')}"})
    except httpx.HTTPError as e:
        return {**out, "error": f"search failed: {type(e).__name__}", "charged": False}
    if r.status_code != 200:
        # 432 plan limit / 433 pay-as-you-go limit: off until the next check; 429 rate limit: a short pause
        cool = {429: 60, 432: 3600, 433: 3600, 434: 300}.get(r.status_code, 0)
        return {**out, "error": f"search failed: HTTP {r.status_code}", "charged": False, "cooldown_s": cool}
    for item in (r.json().get("results") or [])[:count]:
        url = item.get("url") or ""
        if not check_url(url):
            out["hits"].append(_hit(url, item.get("title"), item.get("content"), item.get("published_date"),
                                    "tavily"))
    return out


async def _serpapi(query: str, params: dict[str, Any], count: int, freshness: str | None) -> dict[str, Any]:
    out = _out("serpapi")
    p = {"engine": "google", "q": query[:400], "api_key": _key("serpapi"), "google_domain": "google.com.tw"}
    if params.get("country"):
        p["gl"] = str(params["country"]).lower()
    if params.get("search_lang"):
        p["hl"] = "zh-tw"
    if freshness in _FRESH_TBS:
        p["tbs"] = _FRESH_TBS[freshness]
    try:
        async with httpx.AsyncClient(timeout=_timeout("serpapi")) as client:
            r = await client.get(SERPAPI_URL, params=p)
    except httpx.HTTPError as e:
        return {**out, "error": f"search failed: {type(e).__name__}", "charged": False}
    try:
        data = r.json()
    except ValueError:
        data = {}
    err = str(data.get("error") or "")
    if r.status_code != 200:
        # SerpApi only counts successful searches; 429 = out of searches or over the hourly throughput
        return {**out, "error": f"search failed: HTTP {r.status_code}", "charged": False,
                "cooldown_s": 3600 if r.status_code == 429 else 0}
    if err and "hasn't returned any results" not in err:
        return {**out, "error": f"search failed: {err[:120]}", "charged": False}
    for item in (data.get("organic_results") or [])[:count]:
        url = item.get("link") or ""
        if not check_url(url):
            out["hits"].append(_hit(url, item.get("title"), item.get("snippet"), item.get("date"), "serpapi"))
    return out


def _client() -> httpx.AsyncClient:
    """One keep-alive client per event loop, so SearXNG connections stay open between searches."""
    loop = asyncio.get_running_loop()
    c = _clients.get(id(loop))
    if c is None or c.is_closed:
        c = httpx.AsyncClient(
            timeout=float(_cfg().get("searxng_timeout_s", 8)),
            limits=httpx.Limits(max_keepalive_connections=5, keepalive_expiry=60),
            trust_env=False,  # SearXNG is on the internal network; its own outgoing traffic uses the proxy
        )
        _clients.clear()
        _clients[id(loop)] = c
    return c


async def _searxng(query: str, params: dict[str, Any], count: int, freshness: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"hits": [], "error": None, "provider": "searxng"}
    q = {"q": query[:400], "format": "json"}
    if params.get("search_lang"):
        q["language"] = "zh-TW"
    if freshness in _FRESH_WORD:
        q["time_range"] = _FRESH_WORD[freshness]
    try:
        r = await _client().get(get_settings().searxng_url.rstrip("/") + "/search", params=q)
    except httpx.HTTPError as e:
        out["error"] = f"search failed: {type(e).__name__}"
        return out
    if r.status_code != 200:
        out["error"] = f"search failed: HTTP {r.status_code}"
        return out
    try:
        items = r.json().get("results") or []
    except ValueError:
        out["error"] = "search failed: bad response"
        return out
    seen: set[str] = set()
    for item in items:
        url = item.get("url") or ""
        if not url or url in seen or check_url(url):
            continue
        seen.add(url)
        out["hits"].append(_hit(url, item.get("title"), item.get("content"), item.get("publishedDate"), "searxng"))
        if len(out["hits"]) >= count:
            break
    return out


_CALL = {"brave": _brave, "tavily": _tavily, "serpapi": _serpapi}


async def run_search(query: str, params: dict[str, Any], *, count: int = 5, freshness: str | None = None,
                     providers: tuple[str, ...] | None = None,
                     soft_caps: dict[str, int] | None = None) -> dict[str, Any]:
    """{hits[{url,title,snippet,domain,age,provider}], error, provider, cached}. `params` are the Brave-style
    locale params (country, search_lang); the caller has already run the Gate 0 check on `query`.
    `providers` limits the API providers tried (default all, SearXNG is always the last resort); `soft_caps` skips a
    provider once this month's count reaches the given number (below its real cap: the LINE group bot)."""
    ttl = int(_cfg().get("cache_ttl_s", 14400))
    key = _cache_key(query, params, count, freshness)
    if ttl > 0 and (raw := await state.get_redis().get(key)):
        return {**json.loads(raw), "cached": True}
    out = await _run_search(query, params, count, freshness, providers, soft_caps or {})
    # An empty SearXNG answer usually means its engines were blocked, so only that is not kept.
    if ttl > 0 and not out["error"] and (out["hits"] or out.get("provider") != "searxng"):
        await state.get_redis().set(key, json.dumps(out, ensure_ascii=False), ex=ttl)
    return {**out, "cached": False}


async def _run_search(query: str, params: dict[str, Any], count: int, freshness: str | None,
                      providers: tuple[str, ...] | None = None,
                      soft_caps: dict[str, int] | None = None) -> dict[str, Any]:
    errors: list[str] = []
    for name in PROVIDERS if providers is None else [p for p in PROVIDERS if p in providers]:
        if name in (soft_caps or {}) and await used(name) >= soft_caps[name]:
            continue
        if not _key(name) or not await _take(name):
            continue
        res = await _CALL[name](query, params, count, freshness)
        if not res.pop("charged"):
            await _refund(name)
        if cool := res.pop("cooldown_s"):
            await state.get_redis().set(_cooldown_key(name), "1", ex=cool)
        if not res["error"]:
            return res
        errors.append(f"{name}: {res['error']}")
    if get_settings().searxng_url:
        res = await _searxng(query, params, count, freshness)
        if res["error"]:
            res["error"] = "; ".join(errors + [f"searxng: {res['error']}"])
        return res
    if errors:
        return {"hits": [], "error": "; ".join(errors), "provider": None}
    return {"hits": [], "error": "web search is not configured", "provider": None}

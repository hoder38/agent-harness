from datetime import datetime

import httpx
import pytest

from app.settings import get_settings
from app.tools import search_backend as sb
from app.tools.web import html_to_text


class Resp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data or {}

    def json(self):
        return self._data


class Http:
    """Stands in for httpx.AsyncClient; answers per URL host from `replies` (Resp or exception)."""

    replies: dict = {}
    calls: list = []

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def _answer(self, url, payload):
        name = next(n for n in ("brave", "tavily", "serpapi", "searxng") if n in url)
        Http.calls.append((name, payload))
        res = Http.replies[name]
        if isinstance(res, Exception):
            raise res
        return res

    async def get(self, url, params=None, headers=None):
        return await self._answer(url, params)

    async def post(self, url, json=None, headers=None):
        return await self._answer(url, json)


OK = {
    "brave": Resp(200, {"web": {"results": [{"title": "B", "url": "https://b.example/x", "description": "brave"}]}}),
    "tavily": Resp(200, {"results": [{"title": "T", "url": "https://t.example/x", "content": "tavily text",
                                      "published_date": "Tue, 11 Mar 2025 17:00:00 GMT"}]}),
    "serpapi": Resp(200, {"organic_results": [{"title": "G &amp; 1", "link": "https://g.example/x",
                                               "snippet": "<b>google</b> snippet", "date": "Nov 1, 2026"}]}),
    "searxng": Resp(200, {"results": [
        {"url": "https://s.example/1", "title": "S", "content": "searx", "publishedDate": "2026-11-01"},
        {"url": "https://s.example/1", "title": "dup", "content": ""},
        {"url": "file:///etc/passwd", "title": "bad", "content": ""}]}),
}


@pytest.fixture
def http(monkeypatch, redis):
    for k in ("brave_api_key", "tavily_api_key", "serpapi_api_key"):
        monkeypatch.setattr(get_settings(), k, "k")
    monkeypatch.setattr(get_settings(), "searxng_url", "http://searxng:8080")
    monkeypatch.setattr(sb.httpx, "AsyncClient", Http)
    monkeypatch.setattr(sb, "_client", lambda: Http())
    Http.replies, Http.calls = dict(OK), []
    return Http


def names(http):
    return [n for n, _ in http.calls]


async def test_each_provider_is_used_until_its_monthly_cap_then_the_next(http, monkeypatch):
    monkeypatch.setattr(sb, "monthly_limit", lambda name: {"brave": 2, "tavily": 1, "serpapi": 1}[name])
    providers = [(await sb.run_search(f"q{i}", {}))["provider"] for i in range(6)]
    assert providers == ["brave", "brave", "tavily", "serpapi", "searxng", "searxng"]
    assert [await sb.used(n) for n in sb.PROVIDERS] == [2, 1, 1]  # refused reservations are given back


async def test_quota_counters_are_per_provider_and_month(redis):
    assert sb.quota_key("brave", datetime(2026, 11, 30, 23, 59)) == "brave:calls:2026-11"
    assert sb.quota_key("tavily", datetime(2026, 12, 1, 0, 0)) == "tavily:calls:2026-12"


@pytest.mark.parametrize("failure,cooldown", [(Resp(432), True), (Resp(500), False), (httpx.ReadTimeout("t"), False)])
async def test_failure_moves_to_the_next_provider_without_using_quota(http, redis, failure, cooldown):
    http.replies["tavily"] = failure
    http.replies["brave"] = Resp(503)
    out = await sb.run_search("q", {}, freshness="pw")
    assert out["provider"] == "serpapi" and out["error"] is None
    assert names(http) == ["brave", "tavily", "serpapi"]
    assert http.calls[1][1]["time_range"] == "week" and http.calls[2][1]["tbs"] == "qdr:w"
    assert await sb.used("brave") == 0 and await sb.used("tavily") == 0 and await sb.used("serpapi") == 1
    assert bool(await redis.exists("tavily:cooldown")) == cooldown
    http.calls.clear()
    await sb.run_search("q2", {})
    assert ("tavily" in names(http)) != cooldown  # a plan-limit answer pauses Tavily


async def test_results_are_normalised_per_provider(http, monkeypatch):
    params = {"country": "TW", "search_lang": "zh-hant"}
    out = await sb.run_search("台北", params)
    assert out["hits"][0]["provider"] == "brave" and http.calls[0][1]["country"] == "TW"
    monkeypatch.setattr(get_settings(), "brave_api_key", "")
    out = await sb.run_search("台北 1", params)
    assert out["hits"] == [{"url": "https://t.example/x", "title": "T", "snippet": "tavily text",
                            "domain": "t.example", "age": "Tue, 11 Mar 2025 17:00:00 GMT", "provider": "tavily"}]
    assert http.calls[-1][1]["country"] == "taiwan"
    monkeypatch.setattr(get_settings(), "tavily_api_key", "")
    out = await sb.run_search("台北 2", params)
    assert out["hits"] == [{"url": "https://g.example/x", "title": "G & 1", "snippet": "google snippet",
                            "domain": "g.example", "age": "Nov 1, 2026", "provider": "serpapi"}]
    assert {k: http.calls[-1][1][k] for k in ("gl", "hl", "engine")} == {"gl": "tw", "hl": "zh-tw", "engine": "google"}
    monkeypatch.setattr(get_settings(), "serpapi_api_key", "")
    out = await sb.run_search("台北 3", params)
    assert out["hits"] == [{"url": "https://s.example/1", "title": "S", "snippet": "searx", "domain": "s.example",
                            "age": "2026-11-01", "provider": "searxng"}]
    assert http.calls[-1][1]["language"] == "zh-TW"


async def test_serpapi_no_results_is_an_empty_answer_not_an_error(http, monkeypatch):
    for k in ("brave_api_key", "tavily_api_key"):
        monkeypatch.setattr(get_settings(), k, "")
    http.replies["serpapi"] = Resp(200, {"error": "Google hasn't returned any results for this query."})
    out = await sb.run_search("zzqx", {})
    assert out["provider"] == "serpapi" and out["hits"] == [] and out["error"] is None


async def test_results_are_shared_across_turns_for_the_cache_ttl(http, redis):
    first = await sb.run_search("Python  Release", {"country": "TW"})
    again = await sb.run_search("python release", {"country": "TW"})
    assert (first["cached"], again["cached"]) == (False, True) and again["hits"] == first["hits"]
    assert names(http) == ["brave"] and await sb.used("brave") == 1
    assert 0 < await redis.ttl(sb._cache_key("python release", {"country": "TW"}, 5, None)) <= 14400
    await sb.run_search("python release", {"country": "TW"}, freshness="pw")  # other freshness: own entry
    assert names(http) == ["brave", "brave"]
    http.replies.update(brave=Resp(503), tavily=Resp(503), serpapi=Resp(503), searxng=Resp(503))
    assert (await sb.run_search("down", {}))["error"] and (await sb.run_search("down", {}))["error"]
    assert names(http).count("searxng") == 2  # errors are never cached


async def test_without_any_backend_search_is_not_configured(monkeypatch, redis):
    for k in ("brave_api_key", "tavily_api_key", "serpapi_api_key", "searxng_url"):
        monkeypatch.setattr(get_settings(), k, "")
    assert not sb.available()
    assert (await sb.run_search("q", {}))["error"] == "web search is not configured"


def test_html_to_text_keeps_the_article_and_drops_page_chrome():
    article = " ".join(f"Sentence number {i} about the launch of the product." for i in range(40))
    doc = ("<html><head><title>News</title></head><body><nav>Home About Login Cookies</nav>"
           f"<article><h1>Launch</h1><p>{article}</p></article><footer>Copyright spam footer</footer></body></html>")
    title, text = html_to_text(doc)
    assert title == "News" and "Sentence number 39" in text
    assert "Login" not in text and "spam footer" not in text

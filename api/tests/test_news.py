"""News list (§10e): feed parsing, URL canonicalisation and topic tagging."""
from datetime import datetime, timezone

from app import news

NOW = datetime(2026, 12, 9, 3, 0, tzinfo=timezone.utc)
SEARCH = news.search   # conftest's autouse no_news replaces it

RSS = """<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>
<item><title>樂天女孩安芝儇 週末應援 - 自由時報</title><source url="https://ltn.com.tw">自由時報</source>
  <link>https://news.google.com/rss/articles/abc?oc=5</link><pubDate>Wed, 09 Dec 2026 09:30:00 +0800</pubDate></item>
<item><title>聯合報導</title><link>https://www.udn.com/news/story/1/2/?utm_source=rss&amp;id=7</link>
  <description>&lt;p&gt;摘要 &amp;amp; 內容&lt;/p&gt;</description><pubDate>Thu, 01 Jan 1970 08:00:00 +0800</pubDate></item>
<item><title>iThome 新聞</title><link>https://www.ithome.com.tw/news/1</link><pubDate>2026-12-09  10:12:09</pubDate></item>
<item><title>未來</title><link>https://example.com/f</link><pubDate>Thu, 31 Dec 2026 00:00:00 +0000</pubDate></item>
<item><title>沒有連結</title></item>
</channel></rss>"""

RDF = """<?xml version="1.0"?><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns="http://purl.org/rss/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<item><title>德國之聲</title><link>https://www.dw.com/zh/a-1</link><dc:date>2026-12-08T13:21:00Z</dc:date></item>
</rdf:RDF>"""


def test_parse_rss_cleans_titles_urls_and_dates():
    items = news.parse_feed(RSS, "gnews_tw", NOW)
    assert [i["title"] for i in items] == ["樂天女孩安芝儇 週末應援", "聯合報導", "iThome 新聞", "未來"]
    gn, udn, ith, fut = items
    assert gn["source"] == "自由時報" and gn["feed"] == "gnews_tw"
    assert gn["published_at"] == datetime(2026, 12, 9, 1, 30, tzinfo=timezone.utc)
    assert udn["url"] == "https://udn.com/news/story/1/2?id=7" and udn["summary"] == "摘要 & 內容"
    assert udn["published_at"] is None                      # udn's 1970 placeholder
    assert ith["published_at"] == datetime(2026, 12, 9, 2, 12, 9, tzinfo=timezone.utc)   # Taipei local time
    assert fut["published_at"] == NOW                       # future dates are clamped


def test_parse_rdf_feed():
    (item,) = news.parse_feed(RDF, "dw_zh", NOW)
    assert item["url"] == "https://dw.com/zh/a-1" and item["published_at"].day == 8 and item["source"] == "dw_zh"


def test_topics_match_any_alias_case_insensitively():
    topics = [{"name": "安芝儇", "aliases": ["安芝環", "An Ji-hyun"]}]
    assert news.topics_of("Rakuten Girls AN JI-HYUN 應援", topics) == ["安芝儇"]
    assert news.topics_of("安芝環今天主場", topics) == ["安芝儇"]
    assert news.topics_of("中職總冠軍", topics) == []


def test_window_reads_time_words_and_dates():
    tz = news.TZ
    start, end = news.window("今天新聞頭條", NOW)    # 11:00 Taipei: at least the last 12 h
    assert end == NOW and start == datetime(2026, 12, 8, 23, 0, tzinfo=tz)
    start, end = news.window("昨天有什麼新聞", NOW)
    assert (start, end) == (datetime(2026, 12, 8, tzinfo=tz), datetime(2026, 12, 9, tzinfo=tz))
    start, end = news.window("這週台股", NOW)
    assert (end - start).days == 7
    start, end = news.window("12/7 的新聞", NOW)
    assert start == datetime(2026, 12, 7, tzinfo=tz) and (end - start).days == 1
    assert news.window("OpenAI API 多少錢", NOW) is None
    assert news.window("11/1 的新聞", NOW) is None   # older than the retention


def test_subject_drops_time_and_filler_words():
    assert news.subject("今天新聞頭條有什麼") == ""
    assert news.subject("今天股市如何") == "台股"
    assert news.subject("韓國股市最近怎樣") == "韓國股市"
    assert news.subject("今天韓國有發生什麼大事嗎") == "韓國"
    assert news.subject("黃國昌發生什麼事") == "黃國昌" and news.subject("王偉忠怎麼了") == "王偉忠"
    assert news.subject("周杰倫最近在幹嘛") == "周杰倫"
    assert news.subject("台積電股價") == "台積電股價"   # a company, not the market


async def test_weak_ranked_hits_get_keyword_matches(monkeypatch):
    def hit(c, score, mode):
        return {"cluster_id": c, "score": score, "mode": mode, "title": str(c)}

    async def ranked(subj, span, topic, k, floor):
        return [hit(1, 0.89, "search"), hit(2, 0.4, "search")]

    async def keyword(subj, span, k, score, summary_score):
        assert subj == "黃國昌"
        return [hit(1, score, "keyword"), hit(3, score, "keyword"), hit(4, summary_score, "keyword")]

    monkeypatch.setattr(news, "_ranked", ranked)
    monkeypatch.setattr(news, "_keyword", keyword)
    hits = await SEARCH("黃國昌發生什麼事")
    assert [(h["cluster_id"], h["score"]) for h in hits] == [(1, 0.89), (3, 0.7), (4, 0.5), (2, 0.4)]

    async def strong(subj, span, topic, k, floor):
        return [hit(1, 0.9, "search"), hit(2, 0.8, "search")]

    monkeypatch.setattr(news, "_ranked", strong)
    assert [h["cluster_id"] for h in await SEARCH("今天股市如何")] == [1, 2]   # enough: no keyword query


async def test_section_name_lists_that_sections_headlines(monkeypatch):
    calls = []

    async def headlines(span, k, feeds=None):
        calls.append(feeds)
        return [] if len(calls) == 1 and feeds == ["ltn_novelty"] else [{"cluster_id": 1, "score": 1.0}]

    async def ranked(*a):
        raise AssertionError("a section question is not reranked")

    monkeypatch.setattr(news, "_headlines", headlines)
    monkeypatch.setattr(news, "_ranked", ranked)
    assert news.section_feeds("娛樂") == ["ltn_entertainment"] and news.section_feeds("娛樂公司") == []
    assert await SEARCH("今天娛樂新聞有什麼") and calls[-1] == ["ltn_entertainment"]
    calls.clear()
    assert await SEARCH("今天趣聞") and calls == [["ltn_novelty"], ["ltn_novelty"]]   # none today: the week's


def test_sender_icon_og_image_and_square_crop():
    import io

    from PIL import Image

    from app import sender_icon

    page = '<meta property="og:image" itemprop="image" content="https://img.ltn.com.tw/a.jpg?x=1&amp;y=2" />'
    assert sender_icon.og_image(page) == "https://img.ltn.com.tw/a.jpg?x=1&y=2"
    assert sender_icon.og_image('<meta property="og:image" content="http://x/a.jpg">') is None
    buf = io.BytesIO()
    Image.new("RGB", (900, 600), "red").save(buf, "PNG")
    out = Image.open(io.BytesIO(sender_icon.square_jpeg(buf.getvalue(), 64)))
    assert out.size == (64, 64) and out.format == "JPEG"


def test_sender_icon_question_detection():
    from app import sender_icon

    for q in ["你的頭像是誰", "大頭貼是誰啊", "你用的照片哪來的", "那張圖片可以給我看原圖嗎 你的圖"]:
        assert sender_icon._ASK.search(q), q
    for q in ["今天有什麼新聞", "幫我看這張照片", "天氣如何"]:
        assert not sender_icon._ASK.search(q), q

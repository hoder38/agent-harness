"""LINE group bot (§4b): cue only on a leading ! or ！, reply-only with @mention, session reset, token trim, edits/unsends,
stickers, media preprocessing, the chat's grounded answering (rewrite, search, pages, links), Brave → SearXNG, and
no owner memory/notes."""
import json

import pytest
from langchain_core.messages import AIMessage

from app import line_group as lg
from app.models import RouterResult
from app.routes import line as line_route

GID = "Cgroup1"
T0 = 1_800_000_000.0


def ev(mid, text=None, *, uid="Ualice", ts=T0, etype="message", mtype="text", self_mention=False, **msg):
    m = {"id": str(mid), "type": mtype, "quoteToken": f"q{mid}", **msg}
    if text is not None:
        m["text"] = text
    if self_mention:
        m["mention"] = {"mentionees": [{"index": 0, "length": 4, "type": "user", "isSelf": True}]}
    return {"type": etype, "webhookEventId": f"W{mid}{etype}{ts}", "replyToken": f"R{mid}",
            "timestamp": int(ts * 1000), "source": {"type": "group", "groupId": GID, "userId": uid}, "message": m}


class FakeLLM:
    """The answer (compose) comes from `script`; the graph's other steps (resolve_request, plan_search) from
    `tasks` by task name, default "{}"."""

    def __init__(self, script):
        self.script, self.tasks, self.seen, self.tools, self.bound = list(script), {}, [], set(), []

    def bind_tools(self, tools, **kw):
        self.tools |= {t.name for t in tools}
        return self

    def bind(self, **kw):
        self.bound.append(kw)
        return self

    async def ainvoke(self, msgs, config=None, **kw):
        task = (config or {}).get("run_name", "compose")
        self.seen.append((task, list(msgs)))
        if task.startswith("compose"):
            return self.script.pop(0)
        return AIMessage(self.tasks.get(task, "{}"))

    def calls(self):
        return [t for t, _ in self.seen]

    def prompt(self, task):
        return next(m for t, m in self.seen if t == task)


@pytest.fixture
def bot(redis, monkeypatch, tmp_path):
    from app.settings import get_settings

    monkeypatch.setattr(get_settings(), "files_root", str(tmp_path))
    replies, extracted = [], []

    async def member_name(stype, cid, uid):
        return {"Uowner": "Owner", "Ualice": "Alice", "Ubob": "Bob"}.get(uid)

    async def reply_messages(token, messages):
        replies.append((token, messages))
        return [{"id": f"B{len(replies)}{i}", "quoteToken": "x"} for i in range(len(messages))]

    async def content(mid, max_bytes, wait_s=60):
        yield b"bytes-" + mid.encode()

    async def extract_text(path, kind, arq):
        extracted.append(kind)
        return {"image": "OCR 菜單 牛肉麵 180", "voice": "明天七點集合"}[kind]

    llm = FakeLLM([AIMessage("答案")])
    fetched = []

    async def fetch_source(url, *, focus, max_chars=8000, ledger_key):
        fetched.append(url)
        return {"url": url, "final_url": url, "title": "頁", "excerpt": f"{url} 的內文", "cached": False}

    from app.tools import sources
    monkeypatch.setattr(sources, "fetch_source", fetch_source)
    monkeypatch.setattr(lg.line, "member_name", member_name)
    monkeypatch.setattr(lg.line, "reply_messages", reply_messages)
    monkeypatch.setattr(lg.line, "content", content)
    monkeypatch.setattr(lg, "extract_text", extract_text)

    routed = []
    route_out = {"tier": "local", "task_type": "chitchat", "needs_web": 0.0}

    async def route(r, text):
        routed.append(text)
        return RouterResult(intent="chat", intent_confidence=1.0, source="jev", **route_out)

    monkeypatch.setattr(lg, "route", route)
    monkeypatch.setattr(lg, "make_llm", lambda alias, ks, timeout_s=0: llm)

    class Bot:
        pass

    b = Bot()
    b.replies, b.extracted, b.llm, b.tmp = replies, extracted, llm, tmp_path
    b.routed, b.route_out, b.fetched = routed, route_out, fetched

    async def send(e):
        await line_route.handle_event(e, None, object())
        await lg.drain()

    b.send = send
    return b


async def _timeline(r):
    sid = await r.hget(lg._meta_key(GID), "sid")
    return sid, await lg.entries(r, sid=sid, cid=GID)


async def test_only_a_bang_prefix_is_a_cue_and_reply_mentions_and_quotes(redis, bot):
    await bot.send(ev(1, "午餐吃什麼"))
    await bot.send(ev(2, "看這個", quotedMessageId="1"))         # a quote without ! is not a cue
    await bot.send(ev(4, "@bot 你好", self_mention=True))        # an @mention alone is not a cue any more
    await bot.send(ev(5, "!!!"))                                 # nothing after the cue
    assert bot.replies == []
    await bot.send(ev(3, "!剛剛說什麼", uid="Ubob", quotedMessageId="1"))
    (token, msgs), = bot.replies
    assert token == "R3"
    m = msgs[0]
    assert m["type"] == "textV2" and m["text"] == "{asker} 答案" and m["quoteToken"] == "q3"
    assert m["substitution"]["asker"]["mentionee"] == {"type": "user", "userId": "Ubob"}
    system, context, q = bot.llm.prompt("compose")
    assert "LINE group" in system.content and "owner's personal assistant" not in system.content
    assert context.content.startswith('<untrusted source="line_group">')
    assert "Alice: 午餐吃什麼" in context.content and "提問引用的訊息" in context.content
    assert "現在提問的是 Bob" in context.content and q.content == "剛剛說什麼"
    _, es = await _timeline(redis)
    assert es[-1]["type"] == "bot" and es[-1]["text"] == "答案" and es[-1]["id"] == "B10"


async def test_fallback_reply_is_sent_but_not_kept_in_the_timeline(redis, bot):
    bot.llm.script[:] = [AIMessage("")]
    await bot.send(ev(1, "!猛呢"))
    (_, msgs), = bot.replies
    assert msgs[0]["text"].endswith(lg.EMPTY_TEXT)
    _, es = await _timeline(redis)
    assert [e["type"] for e in es] == ["text"]
    system, *_ = bot.llm.prompt("compose")
    assert "always answer it" in system.content and "answer only messages" not in system.content


async def test_owner_one_to_one_chat_is_off_and_owner_in_a_group_is_a_member(redis, bot, monkeypatch):
    submitted = []

    async def submit(job, enqueue, delivery=None):
        submitted.append(job.thread_id)

    monkeypatch.setattr(line_route.pipeline, "submit", submit)
    e = ev(9, "hi", uid="Uowner")
    e["source"] = {"type": "user", "userId": "Uowner"}
    await line_route.handle_event(e, None)
    assert submitted == [] and await redis.hget(lg._meta_key(GID), "sid") is None
    await bot.send(ev(10, " ！ hi", uid="Uowner"))
    assert submitted == [] and bot.replies[0][0] == "R10"
    assert bot.routed == ["hi"]          # the router gets the question without the ！ prefix


async def test_session_resets_only_after_idle_hour_and_a_day_since_last_reset(redis, bot):
    await bot.send(ev(1, "a", ts=T0))
    sid0, _ = await _timeline(redis)
    await bot.send(ev(2, "b", ts=T0 + 2 * 3600))           # idle 2 h but reset < 24 h ago → same session
    assert (await _timeline(redis))[0] == sid0
    t = T0 + 2 * 3600
    for i in range(3, 30):                                  # talking every 50 min for a day: never idle 1 h
        t += 3000
        await bot.send(ev(i, "x", ts=t))
    assert (await _timeline(redis))[0] == sid0
    await bot.send(ev(99, "c", ts=t + 3600))               # idle 1 h and last reset > 24 h ago → reset
    sid1, es = await _timeline(redis)
    assert sid1 != sid0 and [e["text"] for e in es] == ["c"]
    assert not await redis.exists(lg._entries_key(GID, sid0))


async def test_token_trim_drops_oldest_and_its_picture(redis, bot, monkeypatch):
    real = lg.cfg
    monkeypatch.setattr(lg, "cfg", lambda channel="line": {**real(channel), "max_history_tokens": 60})
    await bot.send(ev(1, mtype="image"))
    sid, es = await _timeline(redis)
    pic = es[0]["file"]
    assert es[0]["text"] == "OCR 菜單 牛肉麵 180" and es[0]["status"] == "ok"
    assert (bot.tmp / "line-group" / GID / sid / "1").exists()
    await bot.send(ev(2, "很長的一段話" * 10))
    _, es = await _timeline(redis)
    assert [e["id"] for e in es] == ["2"]
    assert not (bot.tmp / "line-group" / GID / sid / "1").exists() and pic


async def test_voice_is_transcribed_and_its_file_deleted(redis, bot):
    await bot.send(ev(5, mtype="audio"))
    sid, es = await _timeline(redis)
    assert es[0]["type"] == "voice" and es[0]["text"] == "明天七點集合" and "file" not in es[0]
    assert not (bot.tmp / "line-group" / GID / sid / "5").exists()
    assert bot.extracted == ["voice"]
    assert not bot.replies   # no wake word, no answer


@pytest.mark.parametrize("text,q", [
    ("小安,明天天氣如何", "明天天氣如何"),
    ("曉按 幫我查一下", "幫我查一下"),
    ("欸 笑岸醬，今天吃什麼", "今天吃什麼"),
    ("Hey 小安 現在幾點", "現在幾點"),
    ("小安", ""),
    ("我覺得小安很可愛", ""),
    ("明天七點集合", ""),
])
def test_wake_question(text, q):
    assert lg.wake_question(text) == q


async def test_voice_starting_with_the_wake_word_is_answered(redis, bot, monkeypatch):
    async def extract_text(path, kind, arq):
        return "小按，明天要帶什麼"

    monkeypatch.setattr(lg, "extract_text", extract_text)
    await bot.send(ev(6, mtype="audio"))
    sid, es = await _timeline(redis)
    assert es[0]["q"] == "明天要帶什麼" and es[0]["answered"] and "file" not in es[0]
    assert bot.replies and bot.replies[0][0] == "R6"
    assert bot.routed[-1] == "明天要帶什麼"


async def test_sticker_keywords_edit_and_unsend(redis, bot):
    await bot.send(ev(1, mtype="sticker", keywords=["Happy", "OK", "Yes"]))
    await bot.send(ev(2, "原本"))
    await bot.send(ev(2, "改過了", etype="messageEdited", ts=T0 + 5))
    await bot.send(ev(3, mtype="image"))
    sid, es = await _timeline(redis)
    assert [lg.render(e).split(": ", 1)[1] for e in es[:2]] == ["[貼圖] Happy, OK, Yes", "原本 (已編輯為「改過了」)"]
    unsend = {"type": "unsend", "webhookEventId": "U3", "timestamp": int(T0 * 1000) + 9,
              "source": {"type": "group", "groupId": GID, "userId": "Ualice"}, "unsend": {"messageId": "1"}}
    await bot.send(unsend)
    _, es = await _timeline(redis)
    assert [e["id"] for e in es] == ["1", "2", "3"]
    assert lg.render(es[0]).endswith("(已收回)")
    assert bot.replies == []

    await bot.send({**unsend, "webhookEventId": "U4", "unsend": {"messageId": "3"}})
    await bot.send(ev(4, "!剛剛誰收回了什麼", uid="Ubob", ts=T0 + 20))
    await bot.send(ev(5, "!有人編輯過訊息嗎", uid="Ubob", ts=T0 + 21))
    await bot.send(ev(6, "!顯示收回跟編輯的訊息", uid="Ubob", ts=T0 + 22))
    unsent, edited, both = (msgs[0]["text"] for _, msgs in bot.replies)
    assert "Alice 收回了" in unsent and "[貼圖] Happy, OK, Yes" in unsent and "改過了" not in unsent
    # The recalled picture rides on the reply (never a push) through a random link that serves only it.
    pics = bot.replies[0][1][1:]
    assert unsent.endswith("Alice 收回了 16:00 的圖片 (附圖 1)") and "OCR" not in unsent and len(pics) == 1 and pics[0]["type"] == "image"
    assert len(bot.replies[1][1]) == 1   # edits only: no pictures
    token = pics[0]["originalContentUrl"].rsplit("/", 1)[1].removesuffix(".jpg")
    assert pics[0]["originalContentUrl"].startswith("https://") and pics[0]["previewImageUrl"].endswith("?p=1")
    path = await lg.recalled_image(redis, token)
    assert path is not None and path.read_bytes() == b"bytes-3"
    assert await lg.recalled_image(redis, "x" * 32) is None
    e = await lg.get_entry(redis, GID, sid, "3")
    await lg.put_entry(redis, GID, sid, {**e, "unsent_ts": None}, new=False)
    assert await lg.recalled_image(redis, token) is None   # only while it is a recalled picture
    assert "Alice 把" in edited and "「原本」改成 「改過了」" in edited and "收回" not in edited.split(":", 1)[1]
    assert "Happy" in both and "改過了" in both
    assert "compose" not in bot.llm.calls()


async def test_edit_that_adds_the_bang_is_answered_once(redis, bot):
    await bot.send(ev(1, "天氣如何"))
    await bot.send(ev(1, "!天氣如何", etype="messageEdited", ts=T0 + 1))
    await bot.send(ev(1, "!天氣如何?", etype="messageEdited", ts=T0 + 2))
    assert [t for t, _ in bot.replies] == ["R1"]
    _, es = await _timeline(redis)
    assert es[0]["text"] == "天氣如何" and es[0]["edits"][-1]["text"] == "!天氣如何?"


async def test_groups_without_the_owner_are_left(redis, bot, monkeypatch):
    left = []

    async def member_name(stype, cid, uid):
        return None

    async def leave(stype, cid):
        left.append(cid)

    monkeypatch.setattr(lg.line, "member_name", member_name)
    monkeypatch.setattr(lg.line, "leave", leave)
    await bot.send(ev(1, "!hi"))
    assert left == [GID] and bot.replies == [] and await redis.hget(lg._meta_key(GID), "sid") is None


async def test_search_reads_pages_and_appends_five_links(redis, bot, monkeypatch):
    from app.tools import search_backend

    calls = []

    async def run_search(q, params, **kw):
        calls.append((q, kw))
        return {"hits": [{"title": f"T{i}", "url": f"https://x{i}.tw/a", "snippet": "S"} for i in range(7)],
                "error": None, "provider": "brave"}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.route_out.update(task_type="lookup", needs_web=0.9)
    bot.llm.tasks["plan_search"] = '{"entity": null, "queries": [{"query": "台北 明天 天氣", "freshness": null}]}'
    bot.llm.script[:] = [AIMessage("明天晴天")]
    await bot.send(ev(1, "!台北明天天氣"))
    assert calls == [("台北 明天 天氣", {"count": 5, "freshness": None, "providers": ("brave",),
                                       "soft_caps": {"brave": lg.cfg()["search"]["brave_max_month"]}})]
    assert len(bot.fetched) == 2                                      # the local model reads the top pages
    assert "https://x0.tw/a 的內文" in bot.llm.prompt("compose")[-1].content
    text = bot.replies[0][1][0]["text"]
    assert text.startswith("{asker} 明天晴天") and "我理解為" not in text
    links = text.split("搜尋結果：\n", 1)[1].splitlines()
    assert len(links) == 5 and links[0].startswith("• T") and "https://x" in links[0]

    bot.route_out.update(task_type="chitchat", needs_web=0.0, tier="cloud_fast")   # local chitchat drops bot replies
    bot.llm.script[:] = [AIMessage("好")]
    bot.llm.seen.clear()
    await bot.send(ev(2, "!謝謝"))
    timeline = "\n".join(str(m.content) for _, ms in bot.llm.seen for m in ms)
    assert "助理(你): 明天晴天" in timeline and "搜尋結果" not in timeline and "https://x" not in timeline
    bot_entry = next(e for e in await lg.entries(redis, GID, await redis.hget(lg._meta_key(GID), "sid"))
                     if e["type"] == "bot")
    assert "https://x0.tw/a" in lg.render(bot_entry, links=True)   # a quoted bot answer keeps its links

async def test_follow_up_is_resolved_from_the_timeline(redis, bot, monkeypatch):
    from app.tools import search_backend

    queries = []

    async def run_search(q, params, **kw):
        queries.append(q)
        return {"hits": [], "error": None}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.route_out.update(task_type="lookup", needs_web=0.9)
    await bot.send(ev(1, "九合一選後有八席立委要補選"))
    bot.llm.tasks["plan_search"] = '{"queries": [{"query": "九合一 立委補選 八席 名單"}]}'
    bot.llm.script[:] = [AIMessage("名單")]
    await bot.send(ev(2, "!哪八位", uid="Ubob"))
    # no rewrite (it translated questions and took subjects from unrelated chat, 2026-12-01): the search plan
    # reads the timeline and the question as asked
    assert bot.llm.calls()[0] == "plan_search" and "resolve_request" not in bot.llm.calls()
    plan = "\n".join(str(m.content) for m in bot.llm.prompt("plan_search"))
    assert "Alice: 九合一選後有八席立委要補選" in plan and "哪八位" in plan
    assert "Alice: 九合一選後有八席立委要補選" in "\n".join(str(m.content) for m in bot.llm.prompt("compose"))
    assert queries == ["九合一 立委補選 八席 名單"]
    assert all(t not in bot.llm.calls() for t in ("confirm_intent", "ask_user")) and len(bot.replies) == 1


async def test_chitchat_is_not_searched(redis, bot, monkeypatch):
    from app.tools import search_backend

    async def run_search(q, params, **kw):
        raise AssertionError("searched")

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.route_out.update(task_type="chitchat", needs_web=0.9)
    bot.llm.script[:] = [AIMessage("你好")]
    await bot.send(ev(1, "!你好"))
    assert bot.llm.calls() == ["compose"] and bot.replies[0][1][0]["text"] == "{asker} 你好"


async def test_creative_follow_up_is_routed_with_what_it_continues_and_written_longer_and_warmer(redis, bot,
                                                                                                 monkeypatch):
    from app.tools import search_backend

    async def run_search(q, params, **kw):
        raise AssertionError("searched")

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.llm.script[:] = [AIMessage("從前從前有一隻貓。")]
    await bot.send(ev(1, "!講一個貓的故事"))
    await bot.send(ev(2, "今天好熱", uid="Ubob"))
    bot.route_out.update(task_type="creative", needs_web=0.9)
    bot.llm.script[:] = [AIMessage("後來貓去旅行了。")]
    await bot.send(ev(3, "!後續呢"))
    assert bot.routed[-1] == "[Previous message] 從前從前有一隻貓。\n[Current message] 後續呢"
    compose = [kw for kw in bot.llm.bound if kw.get("extra_body")][-1]
    assert compose["max_tokens"] == 800 and compose["temperature"] == 0.95 and compose["top_p"] == 0.8
    assert "at most 8 short sentences" in [m for t, m in bot.llm.seen if t == "compose"][-1][0].content
    assert "do not name any" not in [m for t, m in bot.llm.seen if t == "compose"][-1][0].content   # stories may invent shops
    bot.llm.script[:] = [AIMessage("又一隻貓。"), AIMessage("再一隻貓。")]
    await bot.send(ev(4, "!再寫一個", quotedMessageId="2"))       # a quote is what it continues
    assert bot.routed[-1] == "[Previous message] 今天好熱\n[Current message] 再寫一個"
    composed = [m for t, m in bot.llm.seen if t == "compose"]
    prompt = "\n".join(str(m.content) for m in composed[-1][1:])
    assert "今天好熱" in prompt and "從前從前" not in prompt and "群組對話紀錄" not in prompt   # the quote, no timeline
    await bot.send(ev(5, "!再一個"))
    composed = [m for t, m in bot.llm.seen if t == "compose"]
    assert [str(m.content) for m in composed[-1][1:]] == ["再一個"]                            # no quote: the question only


async def test_question_about_pi_herself_is_a_short_in_character_answer_without_search(redis, bot, monkeypatch):
    from app.tools import search_backend

    async def run_search(q, params, **kw):
        raise AssertionError("searched")

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.route_out.update(task_type="persona", needs_web=0.9)
    bot.llm.script[:] = [AIMessage("小安最喜歡滷肉飯！")]
    await bot.send(ev(1, "!妳喜歡吃什麼"))
    compose = [kw for kw in bot.llm.bound if kw.get("extra_body")][-1]
    assert compose["temperature"] == 0.9
    assert "at most 3 short sentences" in [m for t, m in bot.llm.seen if t == "compose"][-1][0].content
    assert "Never say you are an AI" in bot.llm.prompt("compose")[0].content
    assert "do not name any" in bot.llm.prompt("compose")[0].content          # no search: no made-up shops


async def test_local_chitchat_sees_only_the_newest_own_replies_and_a_quoted_one(redis, bot):
    bot.llm.script[:] = [AIMessage("小安剛從海邊吹晚風回來")]
    await bot.send(ev(1, "!妳在幹嘛"))
    await bot.send(ev(2, "今天好熱", uid="Ubob"))

    async def prompt_for(mid, text, **kw):
        bot.llm.script[:] = [AIMessage("好")]
        await bot.send(ev(mid, text, **kw))
        return "\n".join(str(m.content) for m in [m for t, m in bot.llm.seen if t == "compose"][-1][1:])

    p = await prompt_for(3, "!那現在呢")
    assert "今天好熱" in p and "海邊" in p                      # the newest own replies stay (keep_bot_turns)
    p = await prompt_for(4, "!海邊在哪", quotedMessageId="B1")
    assert "海邊" in p                                         # a quoted reply stays
    bot.route_out.update(task_type="factual")
    p = await prompt_for(5, "!剛剛說哪裡")
    assert "海邊" in p                                         # other task types keep the replies


async def test_link_question_reads_the_page_keeps_the_timeline_and_searches_only_when_readable(redis, bot,
                                                                                              monkeypatch):
    from app.tools import search_backend, sources

    searched = []

    async def run_search(q, params, **kw):
        searched.append(q)
        return {"hits": [], "error": None}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.route_out.update(task_type="lookup", needs_web=0.9)
    await bot.send(ev(1, "另一個故事 馬尾短裙妹"))
    await bot.send(ev(2, "這篇好扯 https://ok.tw/p/1?x=y", uid="Ubob"))
    bot.llm.script[:] = [AIMessage("文章在說…")]
    await bot.send(ev(3, "!描述內文", quotedMessageId="2"))
    assert bot.fetched[0] == "https://ok.tw/p/1?x=y"
    msgs = bot.llm.prompt("compose")
    prompt = "\n".join(str(m.content) for m in msgs)
    assert "https://ok.tw/p/1?x=y 的內文" in prompt and "只根據讀到的內文回答" in prompt
    assert "馬尾短裙妹" in prompt and "這篇好扯" in prompt          # timeline and the quoted comment stay
    assert prompt.index("群組對話紀錄") < prompt.index("的內文") < prompt.index("描述內文")
    assert "plan_search" in bot.llm.calls()                         # readable: the planner decides

    async def blocked(url, *, focus, max_chars=8000, ledger_key):
        return {"url": url, "final_url": url, "excerpt": "", "error": "HTTP 403", "cached": False}

    monkeypatch.setattr(sources, "fetch_source", blocked)
    bot.llm.seen.clear()
    searched.clear()
    bot.llm.script[:] = [AIMessage("讀不到")]
    await bot.send(ev(4, "!描述https://www.dcard.tw/f/r/p/2內容"))
    prompt = "\n".join(str(m.content) for m in bot.llm.prompt("compose"))
    assert "連結 https://www.dcard.tw/f/r/p/2:讀不到" in prompt and searched == [] \
        and "plan_search" not in bot.llm.calls()


async def test_search_query_drops_urls(monkeypatch):
    from app.tools import search_backend

    seen = []

    async def run_search(q, params, **kw):
        seen.append(q)
        return {"hits": [], "error": None}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    await lg.group_search("https://www.dcard.tw/f/r/p/2 馬尾 短裙", ledger_key="k")
    assert seen == ["馬尾 短裙"]
    assert (await lg.group_search("https://www.dcard.tw/f/r/p/2", ledger_key="k"))["error"] == "empty query"


def _tl(n, bot_every=0):
    return [{"id": str(i), "type": "bot" if bot_every and i % bot_every == 0 else "text", "uid": "Ua", "name": "A",
             "ts": T0 + i, "text": f"訊息{i} " + "很長的回答" * 20} for i in range(n)]


async def test_long_timeline_keeps_recent_quoted_and_relevant_and_cuts_old_bot_replies(monkeypatch):
    from app.rag import embed

    async def rerank(q, docs):
        assert len(docs) <= 100
        return [0.5 if "訊息3 " in d else 0.0 for d in docs]

    monkeypatch.setattr(embed, "rerank", rerank)
    es = _tl(130, bot_every=5)
    out = await lg.select_entries(es, "問題", quoted_id="50")
    ids = [x["id"] for x in out if isinstance(x, dict)]
    own = ["114", "115", "116", "119", "120", "121"]                 # newest 3 bot replies ±1 (125 is recent)
    assert ids == ["2", "3", "4", "49", "50", "51"] + own + [str(i) for i in range(122, 130)]   # ±1 match, quote
    assert out[0] == 2 and sum(x for x in out if isinstance(x, int)) == 130 - len(ids)
    bots = {x["id"]: x["text"] for x in out if isinstance(x, dict) and x["type"] == "bot"}
    assert bots["50"] == es[50]["text"] and bots["125"] == es[125]["text"]     # quoted, newest: whole
    long = [{**e, "text": e["text"] * 4} for e in es[:16]]
    short = {x["id"]: x["text"] for x in await lg.select_entries(long, "問題", None)}
    assert short["15"] == long[15]["text"] and short["10"].endswith("…") and len(short["10"]) == 301

    async def bot_hit(q, docs):
        return [0.5 if "訊息35 " in d else 0.0 for d in docs]

    monkeypatch.setattr(embed, "rerank", bot_hit)                  # an earlier bot reply is relevant: the topic
    ids = [x["id"] for x in await lg.select_entries(es, "那後來呢", None) if isinstance(x, dict)]
    assert ids[:3] == ["34", "35", "36"]                           # carries on, with the question it answered
    base = lg.cfg()
    monkeypatch.setattr(lg, "cfg", lambda channel=None: {**base, "rank_bot_replies": False})
    ids = [x["id"] for x in await lg.select_entries(es, "那後來呢", None) if isinstance(x, dict)]
    assert "35" not in ids                                          # off: member messages only (→ fallback)

    async def down(q, docs):
        return None

    monkeypatch.setattr(embed, "rerank", down)                     # reranker down: the newest fallback_recent
    ids = [x["id"] for x in await lg.select_entries(es, "問題", None) if isinstance(x, dict)]
    assert ids == [str(i) for i in range(114, 130)]

    async def unrelated(q, docs):
        return [0.001] * len(docs)

    monkeypatch.setattr(embed, "rerank", unrelated)                # nothing scores well: the same fallback
    old_bot = _tl(40)
    old_bot[2] = {**old_bot[2], "type": "bot"}                     # 小安's only reply, far back
    ids = [x["id"] for x in await lg.select_entries(old_bot, "你剛剛推薦的第二家在哪", None) if isinstance(x, dict)]
    assert ids[:3] == ["1", "2", "3"]                              # kept with its question: the topic carries on
    ids = [x["id"] for x in await lg.select_entries(es, "週末要幹嘛", None) if isinstance(x, dict)]
    assert ids == [str(i) for i in range(114, 130)]
    assert len(await lg.select_entries(es, "剛剛大家在聊什麼", None)) == 130   # summary question: everything
    assert len(await lg.select_entries(es, "這在講什麼", "50")) < 130          # ... unless it quotes one
    assert len(await lg.select_entries(es[:16], "問題", None)) == 16          # short: everything

async def test_quoted_picture_goes_to_the_cloud_model(redis, bot, monkeypatch):
    monkeypatch.setattr(lg.media, "_jpeg_uri", lambda path, side: "data:image/jpeg;base64,x")
    await redis.set("gpu_state", "BUSY")                          # → cloud_fast
    await bot.send(ev(1, mtype="image"))
    bot.llm.script[:] = [AIMessage("是菜單")]
    await bot.send(ev(2, "!這是什麼", quotedMessageId="1"))
    content = bot.llm.prompt("compose")[-1].content
    assert isinstance(content, list) and content[1]["type"] == "image_url"
    assert "OCR 菜單" in bot.llm.prompt("compose")[1].content


async def test_never_reads_or_writes_owner_memory_notes_kb_or_history(redis, bot, monkeypatch):
    """A whole session (text, sticker, picture, voice, edit, unsend, a searched cue, a chitchat cue) touches none
    of the owner's memory (recall, extraction, writes), notes, knowledge base, history or pipeline."""
    from app import history, memory, pipeline, vault_writer
    from app.graphs import grounded
    from app.jobs import memory_jobs
    from app.rag import indexer
    from app.rag import store as kb_store
    from app.tools import knowledge, search_backend, vault

    touched = []

    def guard(mod, name):
        assert hasattr(mod, name), f"{mod.__name__}.{name} is gone: update this test"

        def boom(*a, **kw):
            touched.append(f"{mod.__name__}.{name}")
            raise AssertionError("owner data touched")

        monkeypatch.setattr(mod, name, boom)

    for mod, names in ((memory, ("recall", "search", "get", "remember", "update", "forget", "apply_ops",
                                 "extract", "summarize_episode", "get_store")),
                       (memory_jobs, ("after_turn", "extract_memory", "summarize_episode")),
                       (grounded, ("recall_memories", "kb_search")),
                       (kb_store, ("search", "upsert_document")), (indexer, ("add_upload",)),
                       (vault, ("read_tools", "write_tools")), (knowledge, ("kb_tools",)),
                       (vault_writer, ("atomic_write",)),
                       (history, ("load", "save", "after_turn")), (pipeline, ("submit",))):
        for n in names:
            guard(mod, n)

    async def run_search(q, params, **kw):
        return {"hits": [{"title": "T", "url": "https://x.tw", "snippet": "S"}], "error": None}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    await bot.send(ev(1, "我叫小明,記住我喜歡拉麵"))
    await bot.send(ev(2, mtype="sticker", keywords=["happy"]))
    await bot.send(ev(3, mtype="image"))
    await bot.send(ev(4, mtype="audio"))
    await bot.send(ev(5, "錯字", uid="Ubob"))
    await bot.send(ev(5, "改過", uid="Ubob", etype="messageEdited"))
    await bot.send({"type": "unsend", "webhookEventId": "Wu", "timestamp": int(T0 * 1000),
                    "source": {"type": "group", "groupId": GID, "userId": "Ubob"}, "unsend": {"messageId": "5"}})
    bot.route_out.update(task_type="lookup", needs_web=0.9)
    bot.route_out.update(task_type="shopping")                    # shopping is off: answered like a lookup
    bot.llm.script[:] = [AIMessage("拉麵店")]
    await bot.send(ev(6, "!附近拉麵"))
    assert "https://x.tw" in bot.replies[-1][1][0]["text"]
    assert not any(t.startswith("shop") for t in bot.llm.calls())   # never the owner's shopping prefs
    bot.route_out.update(task_type="chitchat", needs_web=0.0)
    bot.llm.script[:] = [AIMessage("嗨")]
    await bot.send(ev(7, "!你記得我叫什麼嗎"))
    assert touched == [] and len(bot.replies) == 2
    assert bot.llm.tools == set()
    keys = sorted(k.decode() if isinstance(k, bytes) else k for k in await redis.keys("*"))
    assert all(k.startswith(("lg:", "dedupe:lg:", "search:", f"ledger:lg:{GID}:")) for k in keys), keys
    files = [p for p in bot.tmp.rglob("*") if p.is_file()]
    assert files and all("line-group" in p.parts for p in files)


async def test_brave_soft_cap_switches_to_searxng(redis, monkeypatch):
    from app.tools import search_backend as sb

    monkeypatch.setattr(sb, "_key", lambda name: "k")
    monkeypatch.setattr(sb.get_settings(), "searxng_url", "http://searxng:8080")
    used_by = []

    async def fake(name):
        async def call(q, p, c, f):
            used_by.append(name)
            return {"hits": [], "error": None, "provider": name, "charged": True, "cooldown_s": 0}
        return call

    monkeypatch.setattr(sb, "_CALL", {n: await fake(n) for n in sb.PROVIDERS})
    monkeypatch.setattr(sb, "_searxng", await fake("searxng"))
    await redis.set(sb.quota_key("brave"), 499)
    await sb.run_search("q1", {}, providers=("brave",), soft_caps={"brave": 500})
    await sb.run_search("q2", {}, providers=("brave",), soft_caps={"brave": 500})
    assert used_by == ["brave", "searxng"]


async def test_leave_wipes_everything(redis, bot):
    await bot.send(ev(1, mtype="image"))
    sid, _ = await _timeline(redis)
    await bot.send({"type": "leave", "timestamp": int(T0 * 1000), "source": {"type": "group", "groupId": GID}})
    assert not await redis.exists(lg._meta_key(GID), lg._entries_key(GID, sid))
    assert not (bot.tmp / "line-group" / GID).exists()


def test_mention_messages_escape_braces():
    from app.channels import line

    m = line.mention_messages("a {b}", "U1", "q")[0]
    assert m["text"] == "{asker} a {{b}}" and json.dumps(m)


async def test_router_tier_when_gpu_free_cloud_until_the_daily_cap(redis, bot, monkeypatch):
    from langchain_core.messages import AIMessage as A

    assert await lg.pick_model(redis, "local") == "local"
    assert await lg.pick_model(redis, "cloud_strong") == "cloud_fast"       # cloud_strong is never used
    await redis.set("gpu_state", "BUSY")
    assert await lg.pick_model(redis, "local") == "cloud_fast"              # GPU busy: the cloud model
    cap = float(lg.cfg()["cloud_usd_daily"])
    n = round(cap / 0.1)
    bot.llm.script[:] = [A("ok", usage_metadata={"input_tokens": 1_000_000, "output_tokens": 0,
                                                  "total_tokens": 1_000_000})] * n
    for i in range(1, n + 1):                                     # $0.10 each, up to the cap
        await bot.send(ev(i, "!q"))
    assert float(await redis.get(lg._spend_key())) == pytest.approx(cap)
    assert await lg.pick_model(redis, "cloud_fast") == "local_cpu"
    await redis.set("gpu_state", "FREE")
    assert await lg.pick_model(redis, "cloud_fast") == "local"              # over the cap
    await redis.delete(lg._spend_key())
    await redis.set("killswitch", "cloud")
    assert await lg.pick_model(redis, "cloud_fast") == "local"


def test_group_bot_settings_shared_with_channel_overrides(monkeypatch):
    pol = {"group_bot": {"deadline_s": 35, "platform_name": "LINE", "search": {"brave_max_month": 500, "x": 1},
                         "channels": {"line": {"allowed_groups": ["C1"]},
                                      "other": {"deadline_s": 20, "platform_name": "Other",
                                                "search": {"brave_max_month": 100}}}}}
    monkeypatch.setattr(lg.config, "policy", lambda: pol)
    assert lg.cfg()["deadline_s"] == 35 and lg.cfg()["allowed_groups"] == ["C1"] and "channels" not in lg.cfg()
    other = lg.cfg("other")
    assert other["deadline_s"] == 20 and other["search"] == {"brave_max_month": 100, "x": 1}
    assert "allowed_groups" not in other
    assert "a LINE group chat" in lg.system_prompt() and "a Other group chat" in lg.system_prompt("other")
    assert "{platform}" not in lg.system_prompt("other")


def test_drop_repeats_removes_a_looped_answer_but_keeps_short_lines_and_links():
    story = "某位女同事留了一盞昏黃的燈。她把香水味留在你的外套上！愛情就在這一刻悄然降臨。"
    assert lg.drop_repeats(story + story) == story
    assert lg.drop_repeats("好。好。今天很熱。") == "好。好。今天很熱。"
    tail = "搜尋結果：\n• T — https://x.tw"
    assert lg.drop_repeats(f"{story}{story}\n\n{tail}") == f"{story}\n\n{tail}"
    news_tail = "新聞庫：\n• 新聞 — https://news.ltn.com.tw/1 (ltn_sports 2026-12-09 12:00)"
    assert lg.drop_repeats(f"{story}{story}\n\n{news_tail}") == f"{story}\n\n{news_tail}"
    assert lg.strip_links(f"答案\n\n{news_tail}\n\n{tail}") == "答案"


def test_group_policy_has_no_next_steps():
    assert lg.group_policy()["grounding"]["next_steps"] == {"enabled": False}


async def test_members_only_keeps_newest_own_replies_and_quoted(monkeypatch):
    es = _tl(12, bot_every=2)   # bot replies at 0,2,4,6,8,10

    async def fake_entries(r, cid, sid):
        return es

    async def fake_get(r, cid, sid, mid):
        return next(e for e in es if e["id"] == mid)

    monkeypatch.setattr(lg, "entries", fake_entries)
    monkeypatch.setattr(lg, "get_entry", fake_get)
    cue = {"id": "99", "q": "那家在哪", "text": "那家在哪", "quoted": "2", "name": "A"}
    msgs, _ = await lg.build_messages(None, "c", "s", cue, False, members_only=True)
    log = msgs[0].content
    assert all(f"訊息{i} " in log for i in (6, 8, 10, 1, 3, 11))   # newest 3 replies + members
    assert "訊息4 " not in log and "訊息0 " not in log             # older replies gone
    assert log.count("訊息2 ") == 2                                 # the quoted one: in the log and as the quote


def test_persona_schedule_varies_by_day_and_reaches_prompt():
    from datetime import date
    days = [lg.persona_schedule(date(2026, 12, d)) for d in range(1, 15)]
    assert days[0] == lg.persona_schedule(date(2026, 12, 1))
    assert len(set(days)) >= 10
    assert lg.system_prompt().count("上午") == 3


@pytest.fixture
def remind(bot, monkeypatch):
    import time as _time
    from datetime import datetime

    from app import group_remind

    class Resp:
        def __init__(self, data):
            self.status_code, self._d = 200, data

        def json(self):
            return self._d

    quota = {"value": 200, "used": 0}

    async def get(path):
        if path.endswith("/members/count"):
            return Resp({"count": 12})
        if path.endswith("/quota"):
            return Resp({"type": "limited", "value": quota["value"]})
        return Resp({"totalUsage": quota["used"]})

    pushed = []

    async def post(path, payload):
        pushed.append((path, payload))
        return {"sentMessages": [{"id": "P1"}]}

    monkeypatch.setattr(group_remind.line, "_get", get)
    monkeypatch.setattr(group_remind.line, "_post", post)
    when = datetime.fromtimestamp(_time.time() + 2 * 86400, lg.TZ).replace(second=0, microsecond=0)
    bot.llm.tasks["remind_parse"] = json.dumps({"reminder": True, "when": f"{when:%Y-%m-%d %H:%M}", "text": "繳房租"})
    bot.quota, bot.pushed, bot.when, bot.gr = quota, pushed, when, group_remind
    return bot


async def test_reminder_is_set_listed_and_cancelled_with_replies_only(redis, remind):
    await remind.send(ev(1, "!後天提醒大家繳房租"))
    await remind.send(ev(2, "!提醒列表", ts=T0 + 1))
    await remind.send(ev(3, "!取消提醒 1", ts=T0 + 2))
    await remind.send(ev(4, "!提醒列表", ts=T0 + 3))
    texts = [msgs[0]["text"] for _, msgs in remind.replies]
    stamp = f"{remind.when:%m/%d}"
    assert stamp in texts[0] and "繳房租" in texts[0]
    assert "1." in texts[1] and stamp in texts[1]
    assert "已取消" in texts[2] and "沒有待發" in texts[3]
    assert remind.pushed == [] and "compose" not in remind.llm.calls()


async def test_reminder_is_refused_when_the_push_quota_cannot_cover_it(redis, remind):
    remind.quota["used"] = 190
    await remind.send(ev(1, "!後天提醒大家繳房租"))
    assert "額度不夠" in remind.replies[0][1][0]["text"]
    assert await remind.gr.pending(redis, GID) == []


async def test_due_reminder_is_pushed_once_with_an_all_mention(redis, remind):
    await remind.send(ev(1, "!後天提醒大家繳房租"))
    await remind.send(ev(2, "!下週提醒大家開會", ts=T0 + 1))
    first = (await remind.gr.pending(redis, GID))[0]
    await redis.zadd(remind.gr.DUE, {first["id"]: 1})
    assert await remind.gr.remind_cron({}) == 1 and await remind.gr.remind_cron({}) == 0
    (path, payload), = remind.pushed
    m = payload["messages"][0]
    assert path == "/v2/bot/message/push" and payload["to"] == GID
    assert m["text"].startswith("{all} ") and m["substitution"]["all"]["mentionee"] == {"type": "all"}
    assert len(await remind.gr.pending(redis, GID)) == 1


async def test_question_mentioning_reminders_without_a_time_is_answered_normally(redis, bot):
    await bot.send(ev(1, "!提醒我一下牛肉麵多少錢"))
    assert "compose" in bot.llm.calls() and "remind_parse" in bot.llm.calls()

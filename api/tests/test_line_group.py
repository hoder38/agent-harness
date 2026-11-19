"""LINE group bot (§4b): cue only on @bot, reply-only with @mention, session reset, token trim, edits/unsends,
stickers, media preprocessing, Brave → SearXNG, and no owner memory/notes."""
import json

import pytest
from langchain_core.messages import AIMessage

from app import line_group as lg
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
    def __init__(self, script):
        self.script, self.seen = list(script), []

    def bind_tools(self, tools, **kw):
        return self

    def bind(self, **kw):
        return self

    async def ainvoke(self, msgs):
        self.seen.append(list(msgs))
        return self.script.pop(0)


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
    monkeypatch.setattr(lg.line, "member_name", member_name)
    monkeypatch.setattr(lg.line, "reply_messages", reply_messages)
    monkeypatch.setattr(lg.line, "content", content)
    monkeypatch.setattr(lg, "extract_text", extract_text)

    async def jev_tier(text):
        return "local"

    monkeypatch.setattr(lg, "_jev_tier", jev_tier)
    monkeypatch.setattr(lg, "make_llm", lambda alias, ks, timeout_s=0: llm)

    class Bot:
        pass

    b = Bot()
    b.replies, b.extracted, b.llm, b.tmp = replies, extracted, llm, tmp_path

    async def send(e):
        await line_route.handle_event(e, None, object())
        await lg.drain()

    b.send = send
    return b


async def _timeline(r):
    sid = await r.hget(lg._meta_key(GID), "sid")
    return sid, await lg.entries(r, sid=sid, cid=GID)


async def test_only_at_bot_is_a_cue_and_reply_mentions_and_quotes(redis, bot):
    await bot.send(ev(1, "午餐吃什麼"))
    await bot.send(ev(2, "看這個", quotedMessageId="1"))         # a quote without @bot is not a cue
    assert bot.replies == []
    await bot.send(ev(3, "@bot 剛剛說什麼", uid="Ubob", self_mention=True, quotedMessageId="1"))
    (token, msgs), = bot.replies
    assert token == "R3"
    m = msgs[0]
    assert m["type"] == "textV2" and m["text"] == "{asker} 答案" and m["quoteToken"] == "q3"
    assert m["substitution"]["asker"]["mentionee"] == {"type": "user", "userId": "Ubob"}
    prompt = bot.llm.seen[0][1].content
    assert prompt.index("提問引用的訊息") < prompt.index("群組對話紀錄")
    assert "Alice: 午餐吃什麼" in prompt and "Bob @你 問" in prompt
    _, es = await _timeline(redis)
    assert es[-1]["type"] == "bot" and es[-1]["text"] == "答案" and es[-1]["id"] == "B10"


async def test_owner_one_to_one_flow_is_untouched_but_owner_in_a_group_is_not_the_owner_agent(redis, bot,
                                                                                                monkeypatch):
    submitted = []

    async def submit(job, enqueue, delivery=None):
        submitted.append(job.thread_id)
        raise RuntimeError("stop")   # only the routing matters here

    monkeypatch.setattr(line_route.pipeline, "submit", submit)
    e = ev(9, "hi", uid="Uowner")
    e["source"] = {"type": "user", "userId": "Uowner"}
    with pytest.raises(RuntimeError):
        await line_route.handle_event(e, None)
    assert submitted == ["line:Uowner:2"] and await redis.hget(lg._meta_key(GID), "sid") is None
    await bot.send(ev(10, "@bot hi", uid="Uowner", self_mention=True))
    assert submitted == ["line:Uowner:2"] and bot.replies[0][0] == "R10"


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
    monkeypatch.setattr(lg, "cfg", lambda: {**real(), "max_history_tokens": 60})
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


async def test_sticker_keywords_edit_and_unsend(redis, bot):
    await bot.send(ev(1, mtype="sticker", keywords=["Happy", "OK", "Yes"]))
    await bot.send(ev(2, "原本"))
    await bot.send(ev(2, "改過了", etype="messageEdited", ts=T0 + 5))
    await bot.send(ev(3, mtype="image"))
    sid, es = await _timeline(redis)
    assert [lg.render(e).split(": ", 1)[1] for e in es[:2]] == ["[貼圖] Happy, OK, Yes", "改過了 (已編輯)"]
    unsend = {"type": "unsend", "webhookEventId": "U3", "timestamp": int(T0 * 1000) + 9,
              "source": {"type": "group", "groupId": GID, "userId": "Ualice"}, "unsend": {"messageId": "3"}}
    await bot.send(unsend)
    _, es = await _timeline(redis)
    assert [e["id"] for e in es] == ["1", "2"]
    assert not (bot.tmp / "line-group" / GID / sid / "3").exists()
    assert bot.replies == []


async def test_edit_that_adds_at_bot_is_answered_once(redis, bot):
    await bot.send(ev(1, "天氣如何"))
    await bot.send(ev(1, "@bot 天氣如何", etype="messageEdited", ts=T0 + 1, self_mention=True))
    await bot.send(ev(1, "@bot 天氣如何?", etype="messageEdited", ts=T0 + 2, self_mention=True))
    assert [t for t, _ in bot.replies] == ["R1"]


async def test_groups_without_the_owner_are_left(redis, bot, monkeypatch):
    left = []

    async def member_name(stype, cid, uid):
        return None

    async def leave(stype, cid):
        left.append(cid)

    monkeypatch.setattr(lg.line, "member_name", member_name)
    monkeypatch.setattr(lg.line, "leave", leave)
    await bot.send(ev(1, "@bot hi", self_mention=True))
    assert left == [GID] and bot.replies == [] and await redis.hget(lg._meta_key(GID), "sid") is None


async def test_search_only_and_no_owner_memory_or_notes(redis, bot, monkeypatch):
    from app import history
    from app.graphs import grounded
    from app.tools import search_backend, sources, vault

    def boom(*a, **kw):
        raise AssertionError("owner data read")

    for mod, name in ((grounded, "recall_memories"), (grounded, "kb_search"), (sources, "kb_search"),
                      (vault, "read_note"), (history, "load")):
        if hasattr(mod, name):
            monkeypatch.setattr(mod, name, boom)
    calls = []

    async def run_search(q, params, **kw):
        calls.append(kw)
        return {"hits": [{"title": "T", "url": "https://x.tw", "snippet": "S"}], "error": None}

    monkeypatch.setattr(search_backend, "run_search", run_search)
    bot.llm.script[:] = [AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "台北天氣"},
                                                     "id": "c1"}]), AIMessage("晴天 https://x.tw")]
    await bot.send(ev(1, "@bot 台北天氣", self_mention=True))
    assert calls == [{"providers": ("brave",), "soft_caps": {"brave": 500}}]
    assert "晴天" in bot.replies[0][1][0]["text"]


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


async def test_jev_picks_when_gpu_free_cloud_until_the_daily_cap(redis, bot, monkeypatch):
    from langchain_core.messages import AIMessage as A

    tiers = []

    async def jev_tier(text):
        return tiers.pop(0)

    monkeypatch.setattr(lg, "_jev_tier", jev_tier)
    tiers[:] = ["local", "cloud_strong"]
    assert await lg.pick_model(redis, "q") == "local"
    assert await lg.pick_model(redis, "q") == "cloud_fast"       # cloud_strong is never used
    await redis.set("gpu_state", "BUSY")
    assert await lg.pick_model(redis, "q") == "cloud_fast"       # GPU busy: no Jev call
    bot.llm.script[:] = [A("ok", usage_metadata={"input_tokens": 1_000_000, "output_tokens": 0,
                                                  "total_tokens": 1_000_000})] * 5
    for i in range(1, 6):                                         # $0.10 each
        await bot.send(ev(i, "@bot q", self_mention=True))
    assert float(await redis.get(lg._spend_key())) == pytest.approx(0.5)
    assert await lg.pick_model(redis, "q") == "local_cpu"
    await redis.set("gpu_state", "FREE")
    tiers[:] = ["cloud_fast"]
    assert await lg.pick_model(redis, "q") == "local" and tiers == ["cloud_fast"]   # over the cap: Jev not asked
    await redis.delete(lg._spend_key())
    await redis.set("killswitch", "cloud")
    assert await lg.pick_model(redis, "q") == "local"

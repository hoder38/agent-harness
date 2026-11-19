"""LINE group bot (§4b): cue only on @bot, reply-only with @mention, session reset, token trim, edits/unsends,
stickers, media preprocessing, Brave → SearXNG, and no owner memory/notes."""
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
    def __init__(self, script):
        self.script, self.seen, self.tools = list(script), [], set()

    def bind_tools(self, tools, **kw):
        self.tools |= {t.name for t in tools}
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
    b.routed, b.route_out = routed, route_out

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


async def test_owner_one_to_one_chat_is_off_and_owner_in_a_group_is_a_member(redis, bot, monkeypatch):
    submitted = []

    async def submit(job, enqueue, delivery=None):
        submitted.append(job.thread_id)

    monkeypatch.setattr(line_route.pipeline, "submit", submit)
    e = ev(9, "hi", uid="Uowner")
    e["source"] = {"type": "user", "userId": "Uowner"}
    await line_route.handle_event(e, None)
    assert submitted == [] and await redis.hget(lg._meta_key(GID), "sid") is None
    await bot.send(ev(10, "@bot hi", uid="Uowner", self_mention=True))
    assert submitted == [] and bot.replies[0][0] == "R10"
    assert bot.routed == ["hi"]          # the router gets the question without the @bot mention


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
    bot.route_out.update(task_type="lookup", needs_web=0.9)
    bot.llm.script[:] = [AIMessage("", tool_calls=[{"name": "web_search", "args": {"query": "台北 明天 天氣"},
                                                     "id": "c1"}]), AIMessage("晴天 https://x.tw")]
    await bot.send(ev(1, "@bot 台北天氣", self_mention=True))
    assert calls == [{"providers": ("brave",), "soft_caps": {"brave": 500}}] * 2
    assert "晴天" in bot.replies[0][1][0]["text"]
    first = bot.llm.seen[0]
    assert first[2].tool_calls[0]["args"] == {"query": "台北天氣"} and "https://x.tw" in first[3].content


async def test_search_follows_the_chat_rule(redis, bot, monkeypatch):
    from app import config

    real = config.policy
    g = real().get("grounding") or {}
    cases = [("chitchat", 0.9, "none"), ("lookup", 0.1, "none"), ("lookup", 0.9, "force")]
    for task, web, want in cases:
        rr = RouterResult(intent="chat", intent_confidence=1.0, tier="local", source="jev", task_type=task,
                          needs_web=web)
        assert lg.search_mode(rr) == (want if g.get("always_search", True) or want == "none" else "tools")
    monkeypatch.setattr(config, "policy", lambda: {**real(), "grounding": {**g, "always_search": False}})
    rr = RouterResult(intent="chat", intent_confidence=1.0, tier="local", source="jev", needs_web=0.9)
    assert lg.search_mode(rr) == "tools"
    bot.route_out.update(task_type="chitchat", needs_web=0.9)
    bot.llm.script[:] = [AIMessage("你好")]
    await bot.send(ev(1, "@bot 你好", self_mention=True))
    assert len(bot.llm.seen) == 1 and bot.replies[0][1][0]["text"] == "{asker} 你好"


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
    bot.llm.script[:] = [AIMessage("拉麵店 https://x.tw")]
    await bot.send(ev(6, "@bot 附近拉麵", self_mention=True))
    bot.route_out.update(task_type="chitchat", needs_web=0.0)
    bot.llm.script[:] = [AIMessage("嗨")]
    await bot.send(ev(7, "@bot 你記得我叫什麼嗎", self_mention=True))
    assert touched == [] and len(bot.replies) == 2
    assert bot.llm.tools == {"web_search"}
    keys = sorted(k.decode() if isinstance(k, bytes) else k for k in await redis.keys("*"))
    assert all(k.startswith(("lg:", "dedupe:lg:", "search:")) for k in keys), keys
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
    bot.llm.script[:] = [A("ok", usage_metadata={"input_tokens": 1_000_000, "output_tokens": 0,
                                                  "total_tokens": 1_000_000})] * 5
    for i in range(1, 6):                                         # $0.10 each
        await bot.send(ev(i, "@bot q", self_mention=True))
    assert float(await redis.get(lg._spend_key())) == pytest.approx(0.5)
    assert await lg.pick_model(redis, "cloud_fast") == "local_cpu"
    await redis.set("gpu_state", "FREE")
    assert await lg.pick_model(redis, "cloud_fast") == "local"              # over the cap
    await redis.delete(lg._spend_key())
    await redis.set("killswitch", "cloud")
    assert await lg.pick_model(redis, "cloud_fast") == "local"

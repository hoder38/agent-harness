"""Group reminders (owner, 2026-12-09): a member sets a one-off reminder with a ! cue ("!明天9點提醒大家繳房租"); at
that minute the bot pushes it to the group with an @All mention. Setting, listing and cancelling are answered with
the reply token (free); only the reminder itself is a push, which LINE counts once per group member against the
monthly quota, so a reminder is refused when the quota left cannot cover it and the ones already pending."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from . import state
from .channels import line
from .models import LOCAL_MODELS

log = logging.getLogger(__name__)

DUE = "lg:remind:due"       # zset id → due unix time
ITEMS = "lg:remind:items"   # hash id → json {cid, stype, ts, text, uid, name, members}
MAX_DAYS = 60
WEEKDAYS = "一二三四五六日"

_LIST = re.compile(r"^(?:查看?|列出)?(?:提醒|通知)(?:列表|清單|有哪些|有什麼)[?？]?$")
_CANCEL = re.compile(r"^(?:取消|刪除|删除)(?:提醒|通知)\s*#?\s*(\d+|全部)?$")
_SET_HINT = re.compile(r"提醒|通知|叫大家|告訴大家")

PARSE_SYSTEM = (
    "You read a request from a LINE group chat in Taiwan and decide whether it asks to be reminded (or to remind "
    "everyone) of something at a later time. Now is {now} (Asia/Taipei, {weekday}).\n"
    'Reply with JSON only: {{"reminder": true, "when": "YYYY-MM-DD HH:MM", "text": "what to remind, short"}} or '
    '{{"reminder": false}}.\n'
    "Rules: the time is Taipei time; 早上/上午 = AM, 下午/晚上 = PM, 中午 = 12:00; a day without a time is 09:00; a "
    "time without a day is the next time it comes; 半 = :30; 'N分鐘後/N小時後' counts from now. "
    "text drops the time words and 提醒/大家, keeps the thing itself (繳房租, 開會). A question about reminders or "
    'a request without a time is {{"reminder": false}}.'
)


def _now() -> datetime:
    from .line_group import TZ
    return datetime.now(TZ)


def _fmt(ts: float) -> str:
    from .line_group import TZ
    d = datetime.fromtimestamp(ts, TZ)
    return f"{d:%m/%d}({WEEKDAYS[d.weekday()]}) {d:%H:%M}"


async def pending(r, cid: str) -> list[dict[str, Any]]:
    """This group's pending reminders, soonest first (each with its `id`)."""
    out = []
    for rid, due in await r.zrange(DUE, 0, -1, withscores=True):
        raw = await r.hget(ITEMS, rid)
        if raw and (it := json.loads(raw)).get("cid") == cid:
            out.append({**it, "id": rid, "ts": due})
    return out


async def _parse(r, q: str) -> dict[str, Any] | None:
    """{'ts', 'text'} for a reminder request, None when it is not one. The model only reads the time."""
    from . import line_group as lg
    alias = await lg.pick_model(r)
    if alias is None:
        return None
    now = _now()
    llm = lg.make_llm(alias, await state.get_killswitch(r), timeout_s=20)
    kw: dict[str, Any] = {"max_tokens": 200}
    if alias in LOCAL_MODELS:
        kw["extra_body"] = {"think": False}
    msg = await llm.bind(temperature=0, **kw).ainvoke([
        SystemMessage(PARSE_SYSTEM.format(now=f"{now:%Y-%m-%d %H:%M}", weekday="星期" + WEEKDAYS[now.weekday()])),
        HumanMessage(q)], config={"run_name": "remind_parse"})
    content = msg.content if isinstance(msg.content, str) else "".join(
        p.get("text", "") for p in msg.content if isinstance(p, dict))
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", content, flags=re.S), re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        if not data.get("reminder"):
            return None
        when = datetime.strptime(str(data["when"]).strip(), "%Y-%m-%d %H:%M").replace(tzinfo=now.tzinfo)
    except (ValueError, KeyError, TypeError):
        return None
    text = str(data.get("text") or "").strip()[:200]
    return {"ts": when.timestamp(), "text": text or q[:200]}


async def _members(stype: str, cid: str) -> int:
    path = f"/v2/bot/{'room' if stype == 'room' else 'group'}/{cid}/members/count"
    res = await line._get(path)
    return int(res.json().get("count") or 0) if res.status_code == 200 else 0


async def _quota_left() -> int | None:
    """Push messages left this month; None when unlimited or unknown."""
    q, used = await line._get("/v2/bot/message/quota"), await line._get("/v2/bot/message/quota/consumption")
    if q.status_code != 200 or used.status_code != 200 or q.json().get("type") != "limited":
        return None
    return int(q.json().get("value") or 0) - int(used.json().get("totalUsage") or 0)


async def handle(r, cid: str, stype: str, cue: dict[str, Any]) -> str | None:
    """The reply for a reminder command (set, list, cancel); None when the cue is something else."""
    q = (cue.get("q") or "").strip()
    if _LIST.match(q):
        items = await pending(r, cid)
        if not items:
            return "目前沒有待發的提醒。"
        return "待發的提醒:\n" + "\n".join(f"{i}. {_fmt(it['ts'])} {it['text']}" for i, it in enumerate(items, 1))
    if m := _CANCEL.match(q):
        items = await pending(r, cid)
        if not items:
            return "目前沒有待發的提醒。"
        if m.group(1) == "全部":
            pick = items
        elif m.group(1) and 1 <= int(m.group(1)) <= len(items):
            pick = [items[int(m.group(1)) - 1]]
        else:
            return "要取消哪一個?\n" + "\n".join(
                f"{i}. {_fmt(it['ts'])} {it['text']}" for i, it in enumerate(items, 1)) + "\n例如:!取消提醒 1"
        for it in pick:
            await r.zrem(DUE, it["id"])
            await r.hdel(ITEMS, it["id"])
        return "已取消:" + "、".join(f"{_fmt(it['ts'])} {it['text']}" for it in pick)
    if not _SET_HINT.search(q):
        return None
    try:
        got = await _parse(r, q)
    except Exception as e:
        log.info("reminder parse failed: %s", type(e).__name__)
        return None
    if got is None:
        return None
    now = time.time()
    if got["ts"] <= now + 30:
        return f"{_fmt(got['ts'])} 已經過了,請給一個之後的時間。"
    if got["ts"] > now + MAX_DAYS * 86400:
        return f"提醒最多只能設定 {MAX_DAYS} 天內。"
    members = await _members(stype, cid)
    left = await _quota_left()
    if left is not None:
        booked = 0
        for rid in await r.zrange(DUE, 0, -1):
            if raw := await r.hget(ITEMS, rid):
                booked += int(json.loads(raw).get("members") or 0)
        if left - booked < members:
            return f"這個月 LINE 推播額度不夠了(一次提醒要 {members} 則,剩 {max(left - booked, 0)} 則),下個月再設定吧。"
    rid = uuid.uuid4().hex[:12]
    await r.hset(ITEMS, rid, json.dumps({"cid": cid, "stype": stype, "text": got["text"], "uid": cue.get("uid"),
                                         "name": cue.get("name"), "members": members}, ensure_ascii=False))
    await r.zadd(DUE, {rid: got["ts"]})
    log.info("group %s: reminder set for %s", cid[-6:], _fmt(got["ts"]))
    return f"好,{_fmt(got['ts'])} 會提醒大家:{got['text']}"


def push_messages(text: str) -> list[dict]:
    body = f"⏰ 提醒:{text}".replace("{", "{{").replace("}", "}}")
    return [{"type": "textV2", "text": "{all} " + body,
             "substitution": {"all": {"type": "mention", "mentionee": {"type": "all"}}}}]


async def remind_cron(ctx: dict[str, Any]) -> int:
    """Push every reminder that is due. ZREM claims it first, so a reminder is never sent twice."""
    from . import line_group as lg
    r = state.get_redis()
    sent = 0
    for rid in await r.zrangebyscore(DUE, "-inf", time.time()):
        if not await r.zrem(DUE, rid):
            continue
        raw = await r.hget(ITEMS, rid)
        await r.hdel(ITEMS, rid)
        if not raw:
            continue
        it = json.loads(raw)
        msgs = push_messages(it["text"])
        try:
            res = await line._post("/v2/bot/message/push", {"to": it["cid"], "messages": msgs})
        except Exception as e:
            log.warning("group %s: reminder push failed: %s", it["cid"][-6:], type(e).__name__)
            continue
        sent += 1
        now = time.time()
        sid = await lg.session(r, it["cid"], now)
        for s in res.get("sentMessages") or []:
            if s.get("id"):
                await lg.put_entry(r, it["cid"], sid, {"id": str(s["id"]), "uid": None, "name": "助理", "ts": now,
                                                       "type": "bot", "text": f"@All ⏰ 提醒:{it['text']}"})
    return sent


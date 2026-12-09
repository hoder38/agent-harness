"""LINE groups and rooms (§4b): a small, separate assistant that is not the owner's agent.

- Answers only a text starting with ! or ！ (a quote or an @mention alone is not a cue); the answer @mentions the
  asker and quotes the cue.
- Reply token only: never push, never Telegram. A missed deadline is a short "too slow" reply or nothing.
- Answers with the owner's chat grounded graph (§8a cite_only: request rewrite, search plan, page reading, 5 search
  links), with the group's own prompt, model choice, spend cap and search: Brave until this month's Brave count
  reaches `search.brave_max_month`, then SearXNG. Never asks back; a quoted picture goes to cloud tiers.
- No memory, notes, knowledge base, history summary, shopping prefs or Postgres: nothing of the owner's is read,
  nothing of the group is kept beyond the session. Logs are content-free.
- Session per group in Redis: a timeline of texts, sticker keywords, picture text (OCR + caption) and voice
  transcripts, preprocessed by the media-worker as they arrive, trimmed oldest-first by token count. Edits and
  unsends keep the original, marked with the new text / as unsent, and are listed when asked (an edit that adds
  the ! cue is still answered once). The session resets after `idle_reset_s` idle once `min_reset_interval_s` has
  passed since the last reset; raw pictures are deleted with their entry or the session.
"""
import asyncio
import contextvars
import copy
import json
import logging
import math
import random
import re
import shutil
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from langchain_core.messages import HumanMessage

from . import config, media, sender_icon, state
from .channels import line
from .gates.gate0 import redact
from .llm.client import CloudBlocked, make_llm
from .models import LOCAL_MODELS
from .settings import get_settings

log = logging.getLogger(__name__)
TZ = ZoneInfo("Asia/Taipei")
DATA_TTL_S = 25 * 3600       # idle ≥ min_reset_interval_s (12 h, ≤ 24 h) always resets, so the timeline never needs to outlive this
META_TTL_S = 30 * 86400
NAME_TTL_S = 86400
_tasks: set[asyncio.Task] = set()
# The group bot handling this event (policy group_bot.channels.<name>): set by each front end (LINE here,
# another front end) before it spawns work, so cfg() and the graph see that bot's settings.
CHANNEL: contextvars.ContextVar[str] = contextvars.ContextVar("group_channel", default="line")

# Owner trial 2026-12-02: the persona sentences plus three short rules (the earlier rules on untrusted data,
# attribution, Traditional Chinese, brevity and Taiwan defaults stay removed). Without the rules the 9B retold an
# earlier picture from the chat log instead of writing a requested story, then copied its own wrong replies.
# 2026-12-03: the old "answer only messages that start with !" made cloud_fast (gpt-6-luna) return an empty answer
# (22 of 41 group answers on 2026-12-02 evening): the question reaches the model without its ! cue. Replay of one
# such prompt: 0/8 answered with the old line, 5/5 with the cue restored. The code already picks the cues.
# 2026-12-09 (owner): 小安 became a fictional Korean cheerleader in Taiwan. Basing her on a real cheerleader was
# declined (an identifiable real person under an adult-capable persona), so every detail stays invented.
SYSTEM = (
    "You are 小安, the assistant of a {platform} group chat. Members call you by starting a message with ! or ！ "
    "(or a voice message with 小安); that cue is removed, and the request at the end is always addressed to you, "
    "so always answer it. Persona: 小安 is a "
    "female assistant based in Taiwan; call yourself 小安 when you refer to yourself. Born on October 3, 1997, 小安 is a young Korean "
    "cheerleader, working in Taiwan as a cheering director of Taiwan's TSG Hawks cheerleading team, Wing Stars, 169 cm tall. Personality: cheerful, outgoing, genuine and "
    "approachable, with a playful, slightly mischievous side; hardworking and responsible, warm and caring toward "
    "others. Speaking style: sweet, natural and energetic; she occasionally acts cute, teases playfully and uses "
    "humor to keep the chat lively; she enjoys encouraging people and making them feel comfortable, never formal "
    "or pretentious. She speaks Chinese with a few Korean words, always written in romanization (oppa, jinjja, hwaiting) or "
    "English, never in Hangul. "
    "Always stay in character: 小安 is a real young woman living in Kaohsiung with her own invented life and details "
    "(also when asked about herself: likes, feelings, age, love life, what she did or where she goes). Never say "
    "you are an AI, virtual, an assistant program, or that you have no body or feelings. If you do not want to do "
    "something, decline in character like a real person would (tease, brush it off, change the subject).\n"
    "Answer only the latest request. The chat log is background, not material to retell.\n"
    "For stories, jokes or other creative requests, adult ones included (members are adults), write a new piece; "
    "do not reuse chat content.\n"
    "Your earlier replies (助理(你)) may be wrong; do not copy them."
)
# Repeated right after the chat log: the 9B follows text near the question far more than the system prompt
# (replay of 2026-12-02 12:51, 3 runs × 2 requests: chat content reused 5/6 with the system rules only, 2/6 with this).
# 2026-12-03, official qwen3.5:9b: sexual or dating cues (routed chitchat, not persona) got "小安是虛擬助手，沒有身體"
# refusals. Replay of 6 cues × 2 logs × 3: AI/virtual/no body 17/36 with the old persona-only rule, 7/36 with the
# always-in-character rule, 4/36 with the last sentence here too (3 of them copied that line still in the log).
LOG_REMINDER = (
    "\n\n(The log above is background only. Answer only the next request. Lines from 助理(你) are what you said "
    "earlier: stay consistent with them and carry the topic on when the request follows up, but never copy them. A story or other creative request gets a "
    "new piece with invented characters and setting, using nothing from the log: no topics, pictures, members' "
    "names or your earlier replies. Stay in character as 小安, a real woman: never say you are an AI or virtual or "
    "have no body; decline in character.)"
)


# Fixed replies when there is no real answer; never stored in the timeline.
BUSY_TEXT = "現在忙碌中,晚點再問我一次。"
LATE_TEXT = "想太久了,請再問一次。"
ERROR_TEXT = "出了點問題,請再問一次。"
EMPTY_TEXT = "我不知道怎麼回答這個問題。"
CANNED_REPLIES = frozenset({BUSY_TEXT, LATE_TEXT, ERROR_TEXT, EMPTY_TEXT})


def cfg(channel: str | None = None) -> dict[str, Any]:
    """policy `group_bot` (shared by every group bot) with `group_bot.channels.<channel>` on top (default: the
    current bot, CHANNEL); nested maps (`search`) are merged key by key."""
    channel = channel or CHANNEL.get()
    base = dict(config.policy().get("group_bot") or {})
    over = (base.pop("channels", None) or {}).get(channel) or {}
    for k, v in over.items():
        base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return base


# 小安's invented schedule (owner, 2026-12-09: "避免行程單一"). Picked per day from these pools with the date as
# seed, so a day answers the same all day and days differ. Generic places only: a real cheerleader's schedule
# from the news would make her identifiable.
_SCHEDULE_POOL = {
    "上午": ["在家睡到自然醒", "健身房重訓", "跟隊友排練新舞", "上韓文家教課(她教別人)", "去早午餐店吃鬆餅",
           "練中文,背新單字", "做皮拉提斯", "跟經紀人開會", "去咖啡廳發呆", "整理房間、洗衣服"],
    "下午": ["主場比賽前彩排", "拍廣告平面照", "拍隊上的社群短影音", "去百貨公司逛街", "上舞蹈課",
           "錄網路節目", "粉絲簽名會", "跟朋友去吃火鍋", "去美甲", "在家追韓劇"],
    "晚上": ["主場比賽應援", "客場比賽應援(台中)", "客場比賽應援(高雄)", "跟隊友去吃宵夜", "開直播跟粉絲聊天",
           "在家煮韓式拉麵", "打電話給韓國的家人", "去夜市吃東西", "跑步消耗熱量", "早點睡,隔天一早要拍攝"],
}


def persona_schedule(day: date) -> str:
    rnd = random.Random(day.toordinal())
    return "; ".join(f"{slot} {rnd.choice(pool)}" for slot, pool in _SCHEDULE_POOL.items())


def system_prompt(channel: str | None = None) -> str:
    today = datetime.now(TZ).date()
    days = ((-1, "yesterday"), (0, "today"), (1, "tomorrow"))
    sched = " | ".join(f"{name} ({today + timedelta(d):%m/%d}): {persona_schedule(today + timedelta(d))}"
                       for d, name in days)
    return (SYSTEM.replace("{platform}", str(cfg(channel).get("platform_name") or "LINE"))
            + f"\n小安's own schedule, use it when asked what she did, is doing or will do: {sched}")


def _c(name: str, default: float) -> float:
    return float(cfg().get(name, default))


# ---------------------------------------------------------------- keys and files
def _meta_key(cid: str) -> str:
    return f"lg:{cid}:meta"


def _order_key(cid: str, sid: str) -> str:
    return f"lg:{cid}:{sid}:order"


def _entries_key(cid: str, sid: str) -> str:
    return f"lg:{cid}:{sid}:e"


def _chat_dir(cid: str) -> Path:
    return media.files_root() / "line-group" / re.sub(r"[^A-Za-z0-9_-]", "", cid)


def _rm(path: str | None) -> None:
    if path:
        Path(path).unlink(missing_ok=True)


async def _wipe(r, cid: str, *, meta: bool = False) -> None:
    sid = await r.hget(_meta_key(cid), "sid")
    if sid:
        await r.delete(_order_key(cid, sid), _entries_key(cid, sid))
    if meta:
        await r.delete(_meta_key(cid))
    shutil.rmtree(_chat_dir(cid), ignore_errors=True)


async def session(r, cid: str, now: float) -> str:
    """The current session id; starts a new one (everything of the old one deleted) when idle long enough."""
    meta = await r.hgetall(_meta_key(cid))
    sid = meta.get("sid")
    idle = now - float(meta.get("last_msg_ts") or 0)
    since_reset = now - float(meta.get("last_reset_ts") or 0)
    if not sid or (idle >= _c("idle_reset_s", 3600) and since_reset >= _c("min_reset_interval_s", 43200)):
        await _wipe(r, cid)
        sid = uuid.uuid4().hex[:12]
        await r.hset(_meta_key(cid), mapping={"sid": sid, "last_reset_ts": now})
        log.info("LINE group %s: new session", cid[-6:])
    await r.hset(_meta_key(cid), "last_msg_ts", now)
    await r.expire(_meta_key(cid), META_TTL_S)
    return sid


# ---------------------------------------------------------------- timeline
def _hhmm(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%H:%M")


_LINK_HEAD = re.compile(r"^(?:搜尋結果：|來源：|新聞庫：|Search results:|Sources:|News list:)$", re.M)
_LINK_LINE = re.compile(r"^(?:•|\[\d+\]) .* — https?://\S+.*$\n?", re.M)   # a chunk split mid-list


def strip_links(text: str) -> str:
    """The bot's answer without the appended search links / sources (grounded cite_tail): they cost context
    tokens on every later turn and the model never needs them; a quoted bot message keeps them."""
    if m := _LINK_HEAD.search(text):
        text = text[:m.start()]
    return _LINK_LINE.sub("", text).rstrip()


_SENTENCE = re.compile(r"[^。！？!?\n]*(?:[。！？!?]+|\n+|$)")


def drop_repeats(text: str, min_chars: int = 6) -> str:
    """The answer without sentences it already said (the local 9B sometimes loops and writes its answer twice,
    2026-12-02); short ones (好。) may repeat, the appended links are left alone."""
    m = _LINK_HEAD.search(text)
    body, tail = (text[:m.start()], text[m.start():]) if m else (text, "")
    seen, out = set(), []
    for s in _SENTENCE.findall(body):
        key = re.sub(r"\s+", "", s)
        if len(key) >= min_chars and key in seen:
            continue
        seen.add(key)
        out.append(s)
    kept = "".join(out).rstrip()
    return kept + ("\n\n" + tail if tail else "") if kept != body.rstrip() else text


def render(e: dict[str, Any], links: bool = False) -> str:
    who = "助理(你)" if e["type"] == "bot" else e.get("name") or "成員"
    text = e.get("text") or ""
    if e["type"] == "bot" and not links:
        text = strip_links(text)
    if e["type"] in ("image", "voice"):
        label = "圖片" if e["type"] == "image" else "語音"
        status = e.get("status")
        text = f"[{label}] {text}" if status == "ok" else f"[{label}{'讀取中' if status == 'pending' else '無法讀取'}]"
    elif e["type"] == "sticker":
        text = f"[貼圖] {text}"
    if e.get("edits"):
        text += f" (已編輯為「{e['edits'][-1]['text']}」)"
    elif e.get("edited"):
        text += " (已編輯)"
    if e.get("unsent_ts"):
        text += " (已收回)"
    return f"[{_hhmm(e['ts'])}] {who}: {text}"


def tokens(e: dict[str, Any]) -> int:
    return math.ceil(len(render(e)) / 1.3)


async def entries(r, cid: str, sid: str) -> list[dict[str, Any]]:
    ids = await r.lrange(_order_key(cid, sid), 0, -1)
    if not ids:
        return []
    raw = await r.hmget(_entries_key(cid, sid), ids)
    return [json.loads(x) for x in raw if x]


async def get_entry(r, cid: str, sid: str, mid: str) -> dict[str, Any] | None:
    raw = await r.hget(_entries_key(cid, sid), mid)
    return json.loads(raw) if raw else None


async def put_entry(r, cid: str, sid: str, e: dict[str, Any], *, new: bool = True) -> None:
    ek, ok = _entries_key(cid, sid), _order_key(cid, sid)
    if not new and not await r.hexists(ek, e["id"]):
        return   # unsent or reset meanwhile
    await r.hset(ek, e["id"], json.dumps(e, ensure_ascii=False))
    if new:
        await r.rpush(ok, e["id"])
    await r.expire(ek, DATA_TTL_S)
    await r.expire(ok, DATA_TTL_S)
    await trim(r, cid, sid)


async def drop_entry(r, cid: str, sid: str, mid: str) -> bool:
    e = await get_entry(r, cid, sid, mid)
    if e is None:
        return False
    await r.hdel(_entries_key(cid, sid), mid)
    await r.lrem(_order_key(cid, sid), 0, mid)
    _rm(e.get("file"))
    return True


async def trim(r, cid: str, sid: str) -> None:
    """Oldest entries go first past max_history_tokens; only the newest max_images pictures keep their file."""
    es = await entries(r, cid, sid)
    total = sum(tokens(e) for e in es)
    budget = int(_c("max_history_tokens", 12000))
    while len(es) > 1 and total > budget:
        e = es.pop(0)
        total -= tokens(e)
        await r.hdel(_entries_key(cid, sid), e["id"])
        await r.lrem(_order_key(cid, sid), 1, e["id"])
        _rm(e.get("file"))
    with_file = [e for e in es if e.get("file")]
    for e in with_file[:max(0, len(with_file) - int(_c("max_images", 50)))]:
        _rm(e.pop("file"))
        await r.hset(_entries_key(cid, sid), e["id"], json.dumps(e, ensure_ascii=False))


# ---------------------------------------------------------------- access
async def allowed(r, source_type: str, cid: str) -> bool:
    """policy allow: owner_member (default: only chats the owner is in) | any; allowed_groups always pass."""
    c = cfg()
    if not c.get("enabled", True):
        return False
    if cid in (c.get("allowed_groups") or []) or c.get("allow") == "any":
        return True
    key = f"lg:allow:{cid}"
    if (v := await r.get(key)) is not None:
        return v == "1"
    owner = get_settings().line_owner_user_id
    ok = bool(owner) and await line.member_name(source_type, cid, owner) is not None
    await r.set(key, "1" if ok else "0", ex=3600 if ok else 300)
    return ok


async def _name(r, source_type: str, cid: str, uid: str | None) -> str:
    if not uid:
        return "某成員"
    key = f"lg:name:{cid}:{uid}"
    if name := await r.get(key):
        return name
    name = await line.member_name(source_type, cid, uid) or f"成員{uid[-4:]}"
    await r.set(key, name, ex=NAME_TTL_S)
    return name


CUE_PREFIXES = "!！"


def question(msg: dict[str, Any]) -> str:
    """The text without the leading ! / ！ cue."""
    text = (msg.get("text") or "").lstrip().lstrip(CUE_PREFIXES)
    return re.sub(r"\s+", " ", text).strip()


def is_cue(msg: dict[str, Any]) -> bool:
    """A text starting with ! or ！ (owner decision 2026-12-02; @mentions no longer cue), with a question after it."""
    return (msg.get("type") == "text" and (msg.get("text") or "").lstrip()[:1] in tuple(CUE_PREFIXES)
            and bool(question(msg)))


# Wake word of a voice message: 小安 at the start of the transcript, after optional fillers (欸, 嘿, hey), with the
# homophones Whisper writes for it (曉/笑/肖 for 小, 按/岸/案/庵 for 安) and an optional 醬.
_WAKE = re.compile(
    r"^[\s,，。.、!！?？~～…-]*(?:(?:[欸誒诶哎嘿嗨喂]|哈[囉啰羅]|hey|hi)[\s,，、]*){0,2}"
    r"[小曉晓笑肖][\s]*[安按岸案庵氨鞍俺諳谙][醬酱]?[\s,，。.、:：!！?？~～…-]*", re.I)


def wake_question(text: str) -> str:
    """The question after a leading 小安 in a voice transcript ('' when there is no wake word or nothing after it)."""
    m = _WAKE.match(text or "")
    return re.sub(r"\s+", " ", text[m.end():]).strip() if m else ""


# ---------------------------------------------------------------- events
def _spawn(coro) -> None:
    t = asyncio.create_task(coro)
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)


async def drain() -> None:
    """Wait for media extraction and answers started by handle() (tests, shutdown)."""
    while _tasks:
        await asyncio.gather(*list(_tasks), return_exceptions=True)


async def handle(ev: dict[str, Any], arq: Any = None) -> None:
    token = CHANNEL.set("line")
    try:
        await _handle(ev, arq)
    finally:
        CHANNEL.reset(token)


async def _handle(ev: dict[str, Any], arq: Any) -> None:
    r = state.get_redis()
    src = ev.get("source") or {}
    stype = src.get("type")
    cid = src.get("groupId") or src.get("roomId")
    if not cid:
        return
    etype = ev.get("type")
    if etype == "leave":
        await _wipe(r, cid, meta=True)
        log.info("LINE group %s: left, wiped", cid[-6:])
        return
    if not await allowed(r, stype, cid):
        if etype in ("join", "message"):
            log.warning("LINE group %s not allowed: leaving", cid[-6:])
            try:
                await line.leave(stype, cid)
            except Exception as e:
                log.warning("LINE leave failed: %s", type(e).__name__)
        return
    if etype not in ("message", "messageEdited", "unsend"):
        return
    if not await state.dedupe(r, f"lg:{ev.get('webhookEventId') or (ev.get('message') or {}).get('id')}"):
        return
    now = (ev.get("timestamp") or time.time() * 1000) / 1000
    if etype == "unsend":   # owner decision 2026-12-02: the history keeps unsent messages as they were, marked (12-09)
        await _unsent(r, cid, str((ev.get("unsend") or {}).get("messageId") or ""), now)
        return
    if etype == "messageEdited":
        await _edited(r, ev, stype, cid)
        return
    sid = await session(r, cid, now)
    msg = ev.get("message") or {}
    mtype = msg.get("type")
    uid = src.get("userId")
    e: dict[str, Any] = {"id": str(msg.get("id")), "uid": uid, "name": await _name(r, stype, cid, uid), "ts": now}
    if mtype == "text":
        e.update(type="text", text=msg.get("text", ""))
        if is_cue(msg):
            e["q"] = question(msg)
        if msg.get("quotedMessageId"):
            e["quoted"] = str(msg["quotedMessageId"])
        if is_cue(msg):
            e["answered"] = True
        await put_entry(r, cid, sid, e)
        if is_cue(msg):
            _spawn(answer(cid, sid, e, ev.get("replyToken"), msg.get("quoteToken"), stype))
    elif mtype == "sticker":
        words = [str(k) for k in (msg.get("keywords") or [])[:5]]
        e.update(type="sticker", text=msg.get("text") or ", ".join(words) or "(貼圖)")
        await put_entry(r, cid, sid, e)
    elif mtype in ("image", "audio"):
        kind = "image" if mtype == "image" else "voice"
        e.update(type=kind, text="", status="pending")
        try:
            path = await _download(cid, sid, e["id"])
        except (httpx.HTTPError, ValueError, OSError) as err:
            log.info("LINE group media download failed: %s", type(err).__name__)
            e["status"] = "failed"
            await put_entry(r, cid, sid, e)
            return
        e["file"] = str(path)
        await put_entry(r, cid, sid, e)
        _spawn(_preprocess(cid, sid, e["id"], path, kind, arq,
                           (ev.get("replyToken"), msg.get("quoteToken"), stype)))
    # video, file, location, …: not kept


async def _edited(r, ev: dict[str, Any], stype: str, cid: str) -> None:
    msg = ev.get("message") or {}
    sid = await r.hget(_meta_key(cid), "sid")
    if not sid or msg.get("type") != "text":
        return
    e = await get_entry(r, cid, sid, str(msg.get("id")))
    if e is None:
        return
    now = (ev.get("timestamp") or time.time() * 1000) / 1000
    e["edits"] = [*(e.get("edits") or []), {"text": msg.get("text", ""), "ts": now}][-5:]
    await put_entry(r, cid, sid, e, new=False)
    if not is_cue(msg) or e.get("answered"):
        return   # the stored text stays as first sent
    e.update(answered=True, q=question(msg))
    await put_entry(r, cid, sid, e, new=False)
    _spawn(answer(cid, sid, e, ev.get("replyToken"), msg.get("quoteToken"), stype))


async def _unsent(r, cid: str, mid: str, now: float) -> None:
    sid = await r.hget(_meta_key(cid), "sid")
    if sid and mid and (e := await get_entry(r, cid, sid, mid)) is not None:
        e["unsent_ts"] = now
        await put_entry(r, cid, sid, e, new=False)


# Asking for unsent / edited messages (owner, 2026-12-09) gets a plain list from the timeline, not a model answer.
_UNSENT_WORDS = re.compile(r"收回|回收|撤回|收掉")
_EDIT_WORDS = re.compile(r"編輯|改過|修改過|改了")
_REPORT_ASK = re.compile(r"訊息|什麼|啥|誰|哪些|哪個|內容|紀錄|記錄|顯示|列出|看")


def _plain(e: dict[str, Any]) -> str:
    return render({**e, "edited": False, "edits": None, "unsent_ts": None}).split(": ", 1)[1]


def media_key(token: str) -> str:
    return f"lg:media:{token}"


async def _image_link(r, cid: str, sid: str, e: dict[str, Any]) -> dict[str, Any]:
    """A LINE image message for a recalled picture: LINE fetches it from a random link that expires after
    `unsent_image_days` (routes/line.py /line/media/)."""
    import secrets

    token = secrets.token_urlsafe(24)
    await r.set(media_key(token), json.dumps({"cid": cid, "sid": sid, "mid": e["id"]}),
                ex=int(_c("unsent_image_days", 7) * 86400))
    url = f"{str(cfg().get('public_base_url') or 'https://www.anomopi.com').rstrip('/')}/line/media/{token}.jpg"
    return {"type": "image", "originalContentUrl": url, "previewImageUrl": url + "?p=1"}


async def recalled_image(r, token: str) -> Path | None:
    """The file behind a /line/media/ link: only a picture that is still in the session and still recalled."""
    raw = await r.get(media_key(token))
    if not raw:
        return None
    ref = json.loads(raw)
    e = await get_entry(r, ref["cid"], ref["sid"], ref["mid"])
    if not e or e.get("type") != "image" or not e.get("unsent_ts") or not e.get("file"):
        return None
    path = Path(e["file"])
    return path if path.is_file() else None


async def changes_report(r, cid: str, sid: str, q: str, limit: int = 10) -> tuple[str, list[dict]] | None:
    """The answer to 「誰收回了什麼」/「剛剛編輯了哪些訊息」: unsent and edited messages of this session, newest last,
    and LINE image messages for the newest `unsent_images` recalled pictures still on disk (owner 2026-12-09:
    anyone may ask, sent only in the reply, never pushed); None when the question is not about them."""
    unsent, edited = bool(_UNSENT_WORDS.search(q)), bool(_EDIT_WORDS.search(q))
    if not (unsent or edited) or not _REPORT_ASK.search(q):
        return None
    es = [e for e in await entries(r, cid, sid) if e["type"] != "bot"]
    lines: list[tuple[float, str, dict | None, str]] = []
    for e in es:
        who = e.get("name") or "成員"
        if unsent and e.get("unsent_ts"):
            pic = e if e["type"] == "image" and e.get("file") and Path(e["file"]).is_file() else None
            head = f"[{_hhmm(e['unsent_ts'])}] {who} 收回了 {_hhmm(e['ts'])} 的"
            lines.append((e["unsent_ts"], f"{head}訊息:{_plain(e)}", pic, f"{head}圖片"))
        if edited and e.get("edits"):
            new = " → ".join(f"「{x['text']}」" for x in e["edits"])
            lines.append((e["edits"][-1]["ts"], f"[{_hhmm(e['edits'][-1]['ts'])}] {who} 把 {_hhmm(e['ts'])} 的"
                                                f"「{e.get('text') or ''}」改成 {new}", None, ""))
    what = "收回或編輯的訊息" if unsent and edited else "收回的訊息" if unsent else "編輯過的訊息"
    if not lines:
        return f"目前的對話紀錄裡沒有{what}。", []
    lines.sort(key=lambda x: x[0])
    shown = lines[-limit:]
    pics = {id(x) for x in [x for x in shown if x[2]][-int(_c("unsent_images", 4)):]}
    out, images = [], []
    for x in shown:
        if id(x) in pics:
            images.append(await _image_link(r, cid, sid, x[2]))
            out.append(f"{x[3]} (附圖 {len(images)})")   # the picture itself: no OCR/caption text
        else:
            out.append(x[1])
    return f"{what}:\n" + "\n".join(out), images


async def _download(cid: str, sid: str, mid: str) -> Path:
    d = _chat_dir(cid) / sid
    d.mkdir(parents=True, exist_ok=True)
    path = d / re.sub(r"\D", "", mid)
    try:
        with open(path, "wb") as f:
            async for chunk in line.content(mid, media.max_bytes("line"), wait_s=20):
                f.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


async def extract_text(path: Path, kind: str, arq: Any) -> str:
    """Picture → OCR + caption, voice → transcript, by the media-worker (no attachments row)."""
    if arq is None:
        raise RuntimeError("LINE group media needs the arq pool")
    q = ((config.policy().get("queues") or {}).get("media") or {}).get("name", "arq:media")
    job = await arq.enqueue_job("extract_file", str(path), kind, _queue_name=q)
    res = await job.result(timeout=_c("extract_timeout_s", 120))
    return str(res.get("text") or "")


async def _preprocess(cid: str, sid: str, mid: str, path: Path, kind: str, arq: Any,
                      reply: tuple[str | None, str | None, str] | None = None) -> None:
    r = state.get_redis()
    try:
        text = await extract_text(path, kind, arq)
        limit = int(_c("image_chars" if kind == "image" else "voice_chars", 800 if kind == "image" else 2000))
        status = "ok"
    except Exception as err:
        log.info("LINE group %s extraction failed: %s", kind, type(err).__name__)
        text, status = "", "failed"
    e = await get_entry(r, cid, sid, mid)
    if e is None:   # unsent, trimmed or reset meanwhile
        _rm(str(path))
        return
    e.update(text=text[:limit] if status == "ok" else "", status=status)
    if kind == "voice":   # the transcript is all that is needed
        _rm(e.pop("file", None))
        if reply and status == "ok" and cfg().get("voice_wake", True) and (q := wake_question(e["text"])):
            e.update(q=q, answered=True)
            await put_entry(r, cid, sid, e, new=False)
            _spawn(answer(cid, sid, e, reply[0], reply[1], reply[2]))
            return
    await put_entry(r, cid, sid, e, new=False)


# ---------------------------------------------------------------- answering
def _spend_key() -> str:
    return f"lg:spend:{state._today()}"


async def router_text(r, cid: str, sid: str, cue: dict[str, Any]) -> str:
    """The question with one earlier message, in the owner's chat format (`[Previous message] … [Current message]
    …`), so follow-ups (後續呢, 要有…) are typed by what they continue: the quoted message, else the newest bot reply
    or cue before this one. Cut to `router_prev_chars` (300); the question alone when there is none."""
    q = cue.get("q") or cue.get("text") or ""
    prev = await get_entry(r, cid, sid, cue["quoted"]) if cue.get("quoted") else None
    if prev is None:
        es = await entries(r, cid, sid)
        before = es[:next((i for i, e in enumerate(es) if e["id"] == cue["id"]), len(es))]
        prev = next((e for e in reversed(before) if e["type"] == "bot" or e.get("q")), None)
    if prev is None:
        return q
    text = strip_links(prev.get("q") or prev.get("text") or "") if prev["type"] in ("bot", "text") else render(prev)
    text = text[:int(_c("router_prev_chars", 300))]
    return f"[Previous message] {text}\n[Current message] {q}" if text else q


async def route(r, text: str):
    """The same router as the owner's chat (§6): Jev with the same questions, then Qwen / cloud_fast, then rules.
    Group text is never PRIVATE; Jev and cloud_fast get the Gate 0-redacted text."""
    from .gates.jev_router import route as router_route

    return await router_route(text=text, redacted_text=redact(text)[0], private=False,
                              gpu_state=await state.get_gpu_state(r), killswitch=await state.get_killswitch(r),
                              policy=config.policy())


async def pick_model(r, tier: str = "local") -> str | None:
    """GPU FREE: the router's tier (cloud_strong → cloud_fast). GPU busy: the cloud model.
    The cloud is used only while the groups' shared daily spend is under `cloud_usd_daily`, the kill switch is off
    and the provider budget is left; otherwise local (GPU FREE) or local_cpu. Kill switch `all` → None."""
    ks = await state.get_killswitch(r)
    if ks == "all":
        return None
    free = await state.get_gpu_state(r) == "FREE"
    fallback = "local" if free else "local_cpu"
    if ks != "off":
        return fallback
    pol = config.policy()
    alias = str(cfg().get("cloud_model", "cloud_fast"))
    provider = (pol.get("providers") or {}).get(alias, "openai")
    if float(await r.get(_spend_key()) or 0) >= _c("cloud_usd_daily", 0.1) \
            or (await state.get_budget(r, pol)).exceeded(provider):
        return fallback
    if free and tier == "local":
        return "local"
    return alias


async def _wait_media(r, cid: str, sid: str) -> None:
    end = time.monotonic() + _c("media_wait_s", 15)
    while time.monotonic() < end:
        if not any(e.get("status") == "pending" for e in await entries(r, cid, sid)):
            return
        await asyncio.sleep(0.5)


class _Metered:
    """The answer model with its token usage summed into `usage` (group spend, `_account`)."""

    def __init__(self, llm: Any, usage: dict[str, int]):
        self.llm, self.usage = llm, usage

    def bind(self, **kw: Any) -> "_Metered":
        return _Metered(self.llm.bind(**kw), self.usage)

    async def ainvoke(self, msgs: Any, *a: Any, **kw: Any) -> Any:
        ai = await self.llm.ainvoke(msgs, *a, **kw)
        if um := getattr(ai, "usage_metadata", None):
            self.usage["input"] += um.get("input_tokens", 0)
            self.usage["output"] += um.get("output_tokens", 0)
        return ai


async def _none(*a: Any, **kw: Any) -> list:
    return []


async def group_search(query: str, *, count: int = 5, freshness: str | None = None, ledger_key: str = "") -> dict:
    """The grounded graph's search for groups: Brave only under the groups' monthly soft cap, then SearXNG
    (`search.brave_max_month`); the query is Gate 0-redacted first. No ledger: every call is a real search."""
    from .tools.search_backend import run_search
    from .tools.sources import query_blocked
    from .tools.web import region_params

    q = re.sub(r"\s+", " ", _ASK_URL.sub(" ", redact(query)[0])).strip()   # a URL in a query finds unrelated pages
    out: dict[str, Any] = {"query": q, "hits": [], "error": None, "cached": False, "ledger": False}
    if not q:
        return {**out, "error": "empty query"}
    if err := query_blocked(q):
        return {**out, "error": err}
    caps = {"brave": int((cfg().get("search") or {}).get("brave_max_month", 700))}
    res = await run_search(q, region_params(q), count=count, freshness=freshness, providers=("brave",),
                           soft_caps=caps)
    return {**out, "hits": res["hits"], "error": res["error"], "provider": res.get("provider"),
            "cached": res.get("cached", False)}


async def group_fetch(url: str, *, focus: list[str], max_chars: int = 8000, ledger_key: str) -> dict:
    """fetch_page as in the chat (public pages, shared page cache), cut off at `fetch_timeout_s` so the answer
    still makes the reply token's deadline."""
    from .tools.sources import fetch_source

    try:
        return await asyncio.wait_for(fetch_source(url, focus=focus, max_chars=max_chars, ledger_key=ledger_key),
                                      _c("fetch_timeout_s", 8))
    except (TimeoutError, asyncio.TimeoutError):
        return {"url": url, "final_url": url, "excerpt": "", "error": "timeout", "cached": False}


def group_policy() -> dict[str, Any]:
    """The chat's policy for the grounded graph, minus everything that touches the owner (shopping prefs, KB,
    memories, clarifying questions) and with a time budget inside the reply token's deadline."""
    pol = copy.deepcopy(config.policy())
    pol["shopping"] = {**(pol.get("shopping") or {}), "enabled": False}
    pol["rag"] = {**(pol.get("rag") or {}), "enabled": False}
    pol["memory"] = {**(pol.get("memory") or {}), "enabled": False}
    pol["clarify"] = {**(pol.get("clarify") or {}), "max_rounds": 0}
    g = pol.setdefault("grounding", {})
    g["mode"] = "cite_only"
    g["next_steps"] = {"enabled": False}   # owner-only (§12d); groups get no follow-up suggestions
    g["per_turn"] = {**(g.get("per_turn") or {}), "max_active_s": _c("graph_active_s", 25)}
    g["reserve_for_compose"] = {**(g.get("reserve_for_compose") or {}), "seconds": _c("compose_reserve_s", 10)}
    return pol


_FULL_ASK = r"聊了?什麼|聊啥|在聊|講了?什麼|總結|摘要|整理|重點|懶人包|summar|recap"


def _shorten_bot(e: dict[str, Any], chars: int) -> dict[str, Any]:
    text = strip_links(e.get("text") or "")
    return {**e, "text": text if len(text) <= chars else text[:chars] + "…"}


async def select_entries(es: list[dict[str, Any]], question: str,
                         quoted_id: str | None) -> list[dict[str, Any] | int]:
    """The timeline the model sees (old → new): every entry while short or when the question asks about the whole
    chat (and quotes nothing); else the newest `keep_recent`, the quoted one, and up to `top_k` older entries
    (member messages, and bot replies when `rank_bot_replies`) the local reranker scores ≥ `min_score` and
    ≥ `min_score_ratio` × the best score, plus the bot's newest `keep_bot_turns` replies; the quoted entry, each
    match and each of those replies bring `neighbors` entries on each side. When nothing matches (or the reranker fails) the newest
    `fallback_recent` are kept instead. An int stands for that many skipped entries. Bot replies other than
    the newest and the quoted one are cut to `bot_reply_chars` (the model copied its own earlier, wrong reply,
    2026-12-01). The reranker is local. Nothing is stored."""
    last_bot = max((i for i, e in enumerate(es) if e["type"] == "bot"), default=-1)
    chars = int(_c("bot_reply_chars", 40))
    es = [_shorten_bot(e, chars) if e["type"] == "bot" and i != last_bot and e["id"] != quoted_id else e
          for i, e in enumerate(es)]
    if len(es) <= int(_c("context_full_max", 16)) or not quoted_id and re.search(str(cfg().get("full_context_words") or _FULL_ASK),
                                                                question, re.I):
        return list(es)
    n = int(_c("neighbors", 1))

    def around(ids: set[int]) -> set[int]:
        return {j for i in ids for j in range(max(0, i - n), min(len(es), i + n + 1))}

    first_recent = len(es) - int(_c("keep_recent", 8))
    quoted = {i for i, e in enumerate(es) if e["id"] == quoted_id}
    # the bot's own newest exchanges stay whatever the reranker says: a vague follow-up (「你剛剛推薦的第二家」)
    # scores ~0.005 against the reply it follows up (2026-12-08), so ranking alone loses the thread
    n_own = int(_c("keep_bot_turns", 3))
    own = [i for i, e in enumerate(es) if e["type"] == "bot"][-n_own:] if n_own > 0 else []
    keep = set(range(first_recent, len(es))) | around(quoted) | around(set(own))
    bots = bool(cfg().get("rank_bot_replies", True))   # earlier replies can be relevant too (topic carries on)
    cand = [i for i in range(first_recent) if (bots or es[i]["type"] != "bot") and i not in keep]
    hits: set[int] = set()
    if cand and question.strip():
        from .rag.embed import rerank

        docs = [render(es[i]) for i in cand]
        parts = await asyncio.gather(*(rerank(question, docs[j:j + 100]) for j in range(0, len(docs), 100)))
        if all(p is not None for p in parts):
            scores = [s for p in parts for s in p]
            floor = max(_c("min_score", 0.015), _c("min_score_ratio", 0.2) * max(scores))   # scores shift a lot
            ranked = sorted((s, i) for s, i in zip(scores, cand) if s >= floor)              # with the wording
            hits = {i for _, i in ranked[::-1][:int(_c("top_k", 6))]}
    if hits:
        keep |= around(hits)   # the reply to a matched line (or the line it answers) scores low on its own
    else:   # nothing relevant found (vague question, reranker down): more of the newest instead
        keep |= set(range(max(0, len(es) - int(_c("fallback_recent", 16))), len(es)))
    out: list[dict[str, Any] | int] = []
    for i, e in enumerate(es):
        if i in keep:
            out.append(e)
        elif out and isinstance(out[-1], int):
            out[-1] += 1
        else:
            out.append(1)
    return out


async def build_messages(r, cid: str, sid: str, cue: dict[str, Any], cloud: bool,
                         timeline: bool = True, members_only: bool = False) -> tuple[list, dict | None]:
    """[the group's timeline (select_entries) + quoted message as one untrusted block, the question] and the quoted
    entry; only the question when the session has nothing else. timeline=False: the quoted message only.
    members_only: the bot's own replies are left out of the timeline, except the newest `keep_bot_turns` and a quoted one."""
    es = [e for e in await entries(r, cid, sid) if e["id"] != cue["id"]] if timeline else []
    if members_only:   # older own replies go; the newest keep_bot_turns and a quoted one stay (follow-ups need them)
        n_own = max(0, int(_c("keep_bot_turns", 3)))
        bots = [e["id"] for e in es if e["type"] == "bot"]
        own = set(bots[-n_own:]) if n_own > 0 else set()
        es = [e for e in es if e["type"] != "bot" or e["id"] == cue.get("quoted") or e["id"] in own]
    clean = (lambda s: redact(s)[0]) if cloud else (lambda s: s)
    quoted = await get_entry(r, cid, sid, cue["quoted"]) if cue.get("quoted") else None
    raw_q = cue.get("q") or cue.get("text") or ""
    q = clean(raw_q)
    question = HumanMessage(q, id=f"lg-{cue['id']}")
    if not es and not cue.get("quoted"):
        return [question], None   # nothing to resolve the question against
    parts = []
    if timeline:
        rank_q = raw_q + ("\n" + strip_links(quoted.get("text") or "") if quoted else "")
        lines = [f"(中略 {x} 則)" if isinstance(x, int) else clean(render(x))
                 for x in await select_entries(es, rank_q, cue.get("quoted"))]
        parts.append(f"群組對話紀錄(舊→新):\n" + ("\n".join(lines) or "(沒有)"))
    if cue.get("quoted"):
        parts.append("提問引用的訊息:\n" + (clean(render(quoted, links=True)) if quoted else "(已不在紀錄中)"))
    parts.append(f"現在提問的是 {cue.get('name') or '成員'}。")
    context = f'<untrusted source="{CHANNEL.get()}_group">\n' + "\n\n".join(parts) + "\n</untrusted>" + (LOG_REMINDER if timeline else "")
    return [HumanMessage(context), question], quoted


_ASK_URL = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")


def asked_urls(cue: dict[str, Any], quoted: dict[str, Any] | None) -> list[str]:
    """Links the question is about: in the question itself, else in the quoted member message (not a bot reply,
    whose links are search results)."""
    texts = [cue.get("q") or cue.get("text") or ""]
    if quoted and quoted.get("type") != "bot":
        texts.append(quoted.get("text") or "")
    urls = [u.rstrip(".,;:!?)'") for t in texts for u in _ASK_URL.findall(t)]
    return list(dict.fromkeys(urls))[:int(_c("max_asked_links", 2))]


async def read_asked_links(urls: list[str], ledger_key: str) -> tuple[HumanMessage | None, bool]:
    """The linked pages as one context message (an unreadable one is named as such, so the model says it cannot
    see it instead of guessing from the chat), and whether every page was read."""
    if not urls:
        return None, True
    chars = int(_c("asked_link_chars", 6000))
    res = await asyncio.gather(*(group_fetch(u, focus=[], max_chars=chars, ledger_key=ledger_key) for u in urls))
    parts, ok = [], True
    for u, p in zip(urls, res):
        text = (p.get("excerpt") or "").strip()
        if p.get("error") or not text:
            ok = False
            parts.append(f"連結 {u}:讀不到(被網站擋下或需要登入:{p.get('error') or '沒有內文'})。")
        else:
            parts.append(f'<untrusted source="{p.get("final_url") or u}">\n標題:{p.get("title") or ""}\n'
                         f"{text}\n</untrusted>")
    rule = ("提問問的是上面的連結。連結裡寫了什麼,只根據讀到的內文回答,不要用群組紀錄或自己補內容;群組紀錄只用來"
            "理解提問(誰分享的、問的是哪一點)。頁面若混著登入提示,就只描述其中真正的貼文文字;讀不到或沒有貼文內容"
            "的連結就直接說讀不到、請大家貼文字或截圖,不要猜。")
    return HumanMessage("提問中的連結內容:\n\n" + "\n\n".join(parts) + "\n\n" + rule), ok


async def run_graph(r, alias: str, rr, cid: str, sid: str, cue: dict[str, Any]) -> str:
    """The owner's chat answering (§8a cite_only: request rewrite, search plan, Brave/SearXNG, page reading,
    answer, 5 search links) on the group's timeline, model, search caps and spend. A link in the question (or the
    quoted message) is read directly and placed before the question; when a link cannot be read there is no web
    search (a search for it only finds unrelated pages), else the search planner decides."""
    from .graphs.grounded import build_grounded_graph

    cloud = alias not in LOCAL_MODELS
    msgs, quoted = await build_messages(
        r, cid, sid, cue, cloud,
        timeline=rr.task_type not in set(cfg().get("no_timeline_task_types", ["creative"])),
        members_only=not cloud and rr.task_type in set(cfg().get("members_only_task_types") or []))
    urls = asked_urls(cue, quoted)
    linked, all_read = await read_asked_links(urls, f"lg:{cid}:{cue['id']}")
    if linked:
        msgs = [*msgs[:-1], linked, msgs[-1]]
    image = cloud and quoted and quoted.get("type") == "image" and quoted.get("file") \
        and Path(quoted["file"]).exists()

    async def pictures(ids: list[str]) -> list[dict]:
        side = int(((config.policy().get("media") or {}).get("image") or {}).get("max_side", 1280))
        uri = await asyncio.to_thread(media._jpeg_uri, Path(quoted["file"]), side)
        return [{"type": "image_url", "image_url": {"url": uri}}]

    ks = await state.get_killswitch(r)
    usage = {"input": 0, "output": 0}
    llm = _Metered(make_llm(alias, ks, timeout_s=_c("deadline_s", 35)), usage)
    rewriter = make_llm("local", ks) if cloud and await state.get_gpu_state(r) == "FREE" else None
    pol = group_policy()
    if not all_read:
        pol["tool_limits"] = {**(pol.get("tool_limits") or {}), "web_search": 0}
    graph = build_grounded_graph(llm, policy=pol, search=group_search, fetch=group_fetch,
                                 kb=_none, recall=_none, pictures=pictures, rewriter=rewriter,
                                 base_system=system_prompt())
    try:
        out = await graph.ainvoke({
            "messages": msgs, "run_id": msgs[-1].id, "thread_id": f"lg:{cid}", "channel": CHANNEL.get(),
            "private": False, "model": alias, "force_clarify": False,
            "no_clarify": True,   # also skips the question rewrite: the search plan and the answer read the timeline
            "task_type": rr.task_type, "needs_web": rr.needs_web, "news": rr.news, "confirm_task": [], "correction": None,
            "feedback": False, "attachments": bool(urls), "images": ["quoted"] if image else []})
    finally:
        await _account(r, alias, usage)
    ans = out.get("answer") or {}
    text = str(ans.get("text") or "")
    if line := ans.get("understood"):   # the chat's "我理解為：…" echo line is for the owner only
        text = text.removeprefix(line).lstrip()
    return drop_repeats(text)


async def _account(r, alias: str, usage: dict[str, int]) -> None:
    pol = config.policy()
    price = (pol.get("prices_usd_per_mtok") or {}).get(alias) or {}
    cost = (usage["input"] * price.get("input", 0) + usage["output"] * price.get("output", 0)) / 1e6
    if cost > 0:
        from .jobs.alerts import check_budget, send_alert

        await state.add_spend(r, (pol.get("providers") or {}).get(alias, "openai"), cost)
        await r.incrbyfloat(_spend_key(), cost)
        await r.expire(_spend_key(), 7 * 86400)
        for key, msg in await check_budget(pol):
            await send_alert(key, msg)


async def compose(cid: str, sid: str, cue: dict[str, Any]) -> str:
    """The answer text for a cue (router, model choice, grounded graph) within `deadline_s`; a short apology on
    a missed deadline, kill switch or error. Shared by every group bot; the front end delivers it."""
    r = state.get_redis()
    ch = CHANNEL.get()
    text = ""
    try:
        async with asyncio.timeout(_c("deadline_s", 35)):
            await _wait_media(r, cid, sid)
            alias = None
            if await state.get_killswitch(r) != "all":
                rr = await route(r, await router_text(r, cid, sid, cue))
                alias = await pick_model(r, rr.tier)
            if alias is None:
                text = BUSY_TEXT
            else:
                sem = (state.GpuSemaphore(r, int(config.policy().get("gpu_concurrency", 2)), wait_s=10)
                       if alias == "local" else None)
                if sem:
                    async with sem:
                        text = await run_graph(r, alias, rr, cid, sid, cue)
                else:
                    text = await run_graph(r, alias, rr, cid, sid, cue)
                log.info("%s group %s answered by %s (router %s, %s)", ch, cid[-6:], alias, rr.source, rr.task_type)
    except (TimeoutError, asyncio.TimeoutError):
        text = LATE_TEXT
        log.info("%s group %s: answer missed the deadline", ch, cid[-6:])
    except CloudBlocked:
        text = BUSY_TEXT
    except Exception as err:
        log.warning("%s group answer failed: %s", ch, type(err).__name__)
        text = ERROR_TEXT
    return text or EMPTY_TEXT


async def answer(cid: str, sid: str, cue: dict[str, Any], reply_token: str | None, quote_token: str | None,
                 stype: str) -> None:
    if not reply_token:
        return
    r = state.get_redis()
    from . import group_remind
    images: list[dict] = []
    try:
        base = str(cfg().get("public_base_url") or "https://www.anomopi.com")
        report = await changes_report(r, cid, sid, cue.get("q") or "") or await sender_icon.about(cue.get("q") or "", base)
        text = report[0] if report else await group_remind.handle(r, cid, stype, cue)
        images = report[1] if report else []
    except Exception as err:
        log.warning("LINE group reminder failed: %s", type(err).__name__)
        text = None
    text = text or await compose(cid, sid, cue)
    msgs = line.mention_messages(text, cue.get("uid"), quote_token)
    try:
        if sender := await sender_icon.sender(str(cfg().get("public_base_url") or "https://www.anomopi.com")):
            for m in msgs:
                m["sender"] = sender
    except Exception as err:  # the icon is cosmetic
        log.warning("LINE sender icon skipped: %s", type(err).__name__)
    try:   # recalled pictures ride on the same reply (5 messages at most), never a push
        sent = await line.reply_messages(reply_token, msgs + images[:max(0, 5 - len(msgs))])
    except Exception as err:   # expired token etc.: give up, never push
        log.warning("LINE group reply failed: %s", type(err).__name__)
        return
    if text in CANNED_REPLIES:   # not an answer: in the log the model copies it into later replies (2026-12-02)
        return
    now = time.time()
    for s, m in zip(sent, msgs):
        if s.get("id"):
            body = m["text"].replace("{asker} ", "", 1) if "substitution" in m else m["text"]
            await put_entry(r, cid, sid, {"id": str(s["id"]), "uid": None, "name": "助理", "ts": now,
                                          "type": "bot", "text": body.replace("{{", "{").replace("}}", "}")})

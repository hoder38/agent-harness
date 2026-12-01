"""Microsoft Teams group chats and channel threads (§4b): the same group bot as LINE (app/line_group.py) with a
Teams front end. Settings: policy `group_bot` + `group_bot.channels.teams`.

- Answers only when @mentioned; the answer @mentions the asker as a reply to the cue (in the thread in channels).
- Every message is seen only with the RSC permissions in the app manifest (ChatMessage.Read.Chat,
  ChannelMessage.Read.Group); without them Teams sends only @mentions and the timeline has just the questions.
- 1:1 (personal) chats are ignored. A chat the owner (TEAMS_OWNER_AAD_ID) is not in is ignored (a bot cannot
  leave a Teams chat by API); `allowed_groups` (conversation ids) always pass.
- Session, timeline, pictures, router, model, spend cap and answering are the LINE group bot's (shared code);
  Redis keys are `lg:teams:<conversation id>:…`. Edits update the stored text, deletes drop it.
"""
import html
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from . import line_group as lg
from . import media, state
from .channels import teams
from .settings import get_settings

log = logging.getLogger(__name__)
CHANNEL = "teams"
_REPLY_QUOTE = re.compile(r'<blockquote\b[^>]*schema\.skype\.com/Reply[^>]*>.*?</blockquote>', re.S | re.I)
_ITEM_ID = re.compile(r'itemid="([^"]+)"', re.I)


def chat_id(activity: dict[str, Any]) -> str:
    return "teams:" + str((activity.get("conversation") or {}).get("id") or "")


def _clean(fragment: str) -> str:
    fragment = re.sub(r"<at\b[^>]*>(.*?)</at>", r"@\1", fragment, flags=re.S | re.I)
    fragment = re.sub(r"<(br|/p|/div|/li)\b[^>]*>", "\n", fragment, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", "", fragment))
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()


def parse(activity: dict[str, Any]) -> dict[str, Any]:
    """{text, q, quoted, cue, images} of a message activity. The HTML attachment (when present) carries the quote
    of a reply (`schema.skype.com/Reply` blockquote, itemid = the quoted message id); the quote is not part of the
    text. `q` is the text without the @bot mention(s)."""
    self_id = (activity.get("recipient") or {}).get("id")
    self_names = [_clean(m.get("text") or "").lstrip("@") for m in activity.get("entities") or []
                  if m.get("type") == "mention" and (m.get("mentioned") or {}).get("id") == self_id]
    atts = activity.get("attachments") or []
    body = next((a.get("content") for a in atts if a.get("contentType") == "text/html" and a.get("content")),
                None) or activity.get("text") or ""
    quoted = None
    if m := _REPLY_QUOTE.search(body):
        if i := _ITEM_ID.search(m.group(0)):
            quoted = i.group(1)
        body = body[:m.start()] + body[m.end():]
    text = _clean(body)
    q_body = body
    for n in filter(None, self_names):
        q_body = re.sub(rf"<at\b[^>]*>\s*{re.escape(n)}\s*</at>", "", q_body, flags=re.I)
    images = [a["contentUrl"] for a in atts
              if str(a.get("contentType") or "").startswith("image/") and a.get("contentUrl")]
    return {"text": text, "q": re.sub(r"\s+", " ", _clean(q_body)).strip(), "quoted": quoted,
            "cue": bool(self_names) and bool(text), "images": images}


async def allowed(r, activity: dict[str, Any], cid: str) -> bool:
    """policy allow: owner_member (default: only chats/teams the owner is in) | any; allowed_groups always pass
    (Teams conversation ids, with or without the channel thread's `;messageid=`)."""
    c = lg.cfg(CHANNEL)
    if not c.get("enabled", True):
        return False
    conv = str((activity.get("conversation") or {}).get("id") or "")
    if {conv, conv.split(";")[0]} & set(c.get("allowed_groups") or []) or c.get("allow") == "any":
        return True
    key = f"lg:allow:teams:{conv.split(';')[0]}"
    if (v := await r.get(key)) is not None:
        return v == "1"
    owner = get_settings().teams_owner_aad_id
    ok = bool(owner) and await teams.is_member(activity.get("serviceUrl") or "", conv, owner)
    await r.set(key, "1" if ok else "0", ex=3600 if ok else 300)
    return ok


def _ts(activity: dict[str, Any]) -> float:
    try:
        return datetime.fromisoformat(str(activity.get("timestamp"))).timestamp()
    except ValueError:
        return time.time()


async def handle(activity: dict[str, Any], arq: Any = None) -> None:
    token = lg.CHANNEL.set(CHANNEL)   # tasks spawned below keep it; the caller's context does not
    try:
        await _handle(activity, arq)
    finally:
        lg.CHANNEL.reset(token)


async def _handle(activity: dict[str, Any], arq: Any) -> None:
    r = state.get_redis()
    conv = activity.get("conversation") or {}
    if not conv.get("id") or conv.get("conversationType") not in ("groupChat", "channel"):
        return
    cid = chat_id(activity)
    atype = activity.get("type")
    bot_id = (activity.get("recipient") or {}).get("id")
    if (atype == "conversationUpdate" and any(m.get("id") == bot_id for m in activity.get("membersRemoved") or [])) \
            or (atype == "installationUpdate" and str(activity.get("action", "")).startswith("remove")):
        await lg._wipe(r, cid, meta=True)
        log.info("Teams chat %s: bot removed, wiped", cid[-6:])
        return
    if atype not in ("message", "messageUpdate", "messageDelete"):
        return
    if not await allowed(r, activity, cid):
        log.warning("Teams chat %s not allowed: ignored", cid[-6:])
        return
    if not await state.dedupe(r, f"lg:teams:{atype}:{activity.get('id')}:{activity.get('timestamp')}"):
        return
    mid = str(activity.get("id"))
    if atype == "messageDelete":
        if sid := await r.hget(lg._meta_key(cid), "sid"):
            for e in await lg.entries(r, cid, sid):
                if e["id"] == mid or e["id"].startswith(mid + ":"):
                    await lg.drop_entry(r, cid, sid, e["id"])
        return
    if atype == "messageUpdate":
        await _edited(r, activity, cid)
        return
    sid = await lg.session(r, cid, _ts(activity))
    p = parse(activity)
    sender = activity.get("from") or {}
    base = {"uid": sender.get("id"), "name": sender.get("name") or "某成員", "ts": _ts(activity)}
    cue = None
    if p["text"]:
        e: dict[str, Any] = {"id": mid, **base, "type": "text", "text": p["text"]}
        if p["quoted"]:
            e["quoted"] = p["quoted"]
        if p["cue"]:
            e.update(q=p["q"], answered=True)
            cue = e
        await lg.put_entry(r, cid, sid, e)
    for n, url in enumerate(p["images"][:5]):
        iid = mid if not p["text"] and n == 0 else f"{mid}:img{n}"
        e = {"id": iid, **base, "type": "image", "text": "", "status": "pending"}
        try:
            path = await _download(cid, sid, iid, url)
        except (httpx.HTTPError, ValueError, OSError, RuntimeError) as err:
            log.info("Teams picture download failed: %s", type(err).__name__)
            await lg.put_entry(r, cid, sid, {**e, "status": "failed"})
            continue
        await lg.put_entry(r, cid, sid, {**e, "file": str(path)})
        lg._spawn(lg._preprocess(cid, sid, iid, path, "image", arq))
    if cue:
        lg._spawn(answer(cid, sid, cue, activity))


async def _edited(r, activity: dict[str, Any], cid: str) -> None:
    sid = await r.hget(lg._meta_key(cid), "sid")
    if not sid:
        return
    e = await lg.get_entry(r, cid, sid, str(activity.get("id")))
    if e is None or e.get("type") != "text":
        return
    p = parse(activity)
    cue = p["cue"] and not e.get("answered")
    e.update(text=p["text"], edited=True, **({"answered": True, "q": p["q"]} if cue else {}))
    await lg.put_entry(r, cid, sid, e, new=False)
    if cue:
        lg._spawn(answer(cid, sid, e, activity))


async def _download(cid: str, sid: str, iid: str, url: str) -> Path:
    d = lg._chat_dir(cid) / sid
    d.mkdir(parents=True, exist_ok=True)
    path = d / re.sub(r"[^A-Za-z0-9_-]", "_", iid)
    try:
        with open(path, "wb") as f:
            async for chunk in teams.content(url, media.max_bytes("teams")):
                f.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


async def answer(cid: str, sid: str, cue: dict[str, Any], activity: dict[str, Any]) -> None:
    r = state.get_redis()
    service_url = activity.get("serviceUrl") or ""
    conv = str((activity.get("conversation") or {}).get("id"))
    await teams.typing(service_url, conv)
    text = await lg.compose(cid, sid, cue)
    acts = teams.mention_activities(text, {"id": cue.get("uid"), "name": cue.get("name")})
    now = time.time()
    for i, (a, chunk) in enumerate(zip(acts, _chunks(text, len(acts)))):
        try:
            bid = await teams.send(service_url, conv, a, reply_to=str(activity.get("id")))
        except Exception as err:
            log.warning("Teams group reply failed: %s", type(err).__name__)
            return
        if bid:
            await lg.put_entry(r, cid, sid, {"id": bid, "uid": None, "name": "助理", "ts": now + i / 1000,
                                             "type": "bot", "text": chunk})


def _chunks(text: str, n: int) -> list[str]:
    text = text.strip() or "(empty)"
    return [text[i * teams.MAX_TEXT:(i + 1) * teams.MAX_TEXT] for i in range(n)]

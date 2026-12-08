"""LINE Messaging API: signature check, reply (free) and push (quota)."""
import base64
import hashlib
import hmac
import logging
import asyncio
import time
from collections.abc import AsyncIterator

import httpx

from ..settings import get_settings

log = logging.getLogger(__name__)
MAX_TEXT = 5000


def verify_signature(body: bytes, signature: str | None, secret: str) -> bool:
    if not signature or not secret:
        return False
    mac = hmac.new(secret.encode(), body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(mac).decode(), signature)


def quick_reply(options: list[str] | None) -> dict | None:
    """LINE quickReply: message actions that send the option text back (label ≤20 chars, ≤13 items)."""
    items = []
    for o in (options or [])[:13]:
        o = " ".join(str(o).split())[:300]
        if o:
            label = o if len(o) <= 20 else o[:19] + "…"
            items.append({"type": "action", "action": {"type": "message", "label": label, "text": o}})
    return {"items": items} if items else None


def _messages(text: str, quick: list[str] | None = None) -> list[dict]:
    text = text.strip() or "(empty)"
    chunks = [text[i:i + MAX_TEXT] for i in range(0, len(text), MAX_TEXT)][:5]
    out = [{"type": "text", "text": c} for c in chunks]
    if qr := quick_reply(quick):
        out[-1]["quickReply"] = qr  # LINE shows quick replies only from the last message
    return out


async def _post(path: str, payload: dict) -> dict:
    s = get_settings()
    if not s.line_channel_access_token:
        raise RuntimeError("LINE_CHANNEL_ACCESS_TOKEN not set")
    async with httpx.AsyncClient(timeout=10) as c:  # trust_env → goes through egress proxy
        r = await c.post(
            f"{s.line_api_base}{path}",
            headers={"Authorization": f"Bearer {s.line_channel_access_token}"},
            json=payload,
        )
        r.raise_for_status()
        try:
            return r.json() if r.content else {}
        except ValueError:
            return {}


async def _get(path: str) -> httpx.Response:
    s = get_settings()
    if not s.line_channel_access_token:
        raise RuntimeError("LINE_CHANNEL_ACCESS_TOKEN not set")
    async with httpx.AsyncClient(timeout=10) as c:
        return await c.get(f"{s.line_api_base}{path}",
                           headers={"Authorization": f"Bearer {s.line_channel_access_token}"})


async def reply(reply_token: str, text: str, quick: list[str] | None = None) -> None:
    await _post("/v2/bot/message/reply", {"replyToken": reply_token, "messages": _messages(text, quick)})


async def reply_messages(reply_token: str, messages: list[dict]) -> list[dict]:
    """Reply with ready message objects; returns LINE's `sentMessages` ([{id, quoteToken}])."""
    res = await _post("/v2/bot/message/reply", {"replyToken": reply_token, "messages": messages[:5]})
    return res.get("sentMessages") or []


def mention_messages(text: str, user_id: str | None, quote_token: str | None = None) -> list[dict]:
    """textV2 messages that @mention `user_id` at the start of the first one and quote the asker's message.
    Braces in the answer are escaped (textV2 substitutes `{key}`)."""
    text = text.strip() or "(empty)"
    head = "{asker} " if user_id else ""
    limit = 4000   # room for escaped braces under the 5000-char cap
    chunks = [text[i:i + limit] for i in range(0, len(text), limit)][:5]
    out: list[dict] = []
    for i, c in enumerate(chunks):
        body = c.replace("{", "{{").replace("}", "}}")
        m: dict = {"type": "textV2", "text": (head if i == 0 else "") + body}
        if i == 0 and user_id:
            m["substitution"] = {"asker": {"type": "mention", "mentionee": {"type": "user", "userId": user_id}}}
        if i == 0 and quote_token:
            m["quoteToken"] = quote_token
        out.append(m)
    return out


def _chat_path(source_type: str, chat_id: str) -> str:
    return f"/v2/bot/{'room' if source_type == 'room' else 'group'}/{chat_id}"


async def member_name(source_type: str, chat_id: str, user_id: str) -> str | None:
    """Display name of a group/room member; None when not a member (404) or on error."""
    try:
        r = await _get(f"{_chat_path(source_type, chat_id)}/member/{user_id}")
    except (httpx.HTTPError, RuntimeError) as e:
        log.info("LINE member profile failed: %s", type(e).__name__)
        return None
    if r.status_code != 200:
        return None
    return str(r.json().get("displayName") or "") or None


async def leave(source_type: str, chat_id: str) -> None:
    await _post(f"{_chat_path(source_type, chat_id)}/leave", {})


def thread_id(user_id: str) -> str:
    """The owner's LINE conversation. ":2" retired the first thread (it was locked PRIVATE with old private history)."""
    return f"line:{user_id}:2"


async def push(to: str, text: str) -> None:
    await _post("/v2/bot/message/push", {"to": to, "messages": _messages(text)})


async def deliver(to: str, text: str, reply_token: str | None, reply_ts: float | None, ttl_s: float,
                  quick: list[str] | None = None) -> str:
    """Use the reply token while fresh. A missed window goes to Telegram if configured, else is dropped: LINE push is
    never used for answers (§19, push counts against the monthly quota). Returns 'reply', 'telegram' or 'dropped'."""
    from . import telegram
    if reply_token and reply_ts and time.time() - reply_ts < ttl_s:
        try:
            await reply(reply_token, text, quick)
            return "reply"
        except Exception as e:  # expired / already used
            log.info("LINE reply failed (%s); falling back", e)
    if telegram.configured():
        await telegram.send(text)
        return "telegram"
    log.warning("LINE answer dropped: reply window missed and Telegram not configured")
    return "dropped"


async def content(message_id: str, max_bytes: int, *, wait_s: float = 60) -> AsyncIterator[bytes]:
    """Stream a media message's content. LINE answers 202 while a video/audio is still being prepared."""
    s = get_settings()
    headers = {"Authorization": f"Bearer {s.line_channel_access_token}"}
    url = f"{s.line_data_api_base}/v2/bot/message/{message_id}/content"
    deadline = time.monotonic() + wait_s
    async with httpx.AsyncClient(timeout=60) as c:
        while True:
            async with c.stream("GET", url, headers=headers) as r:
                if r.status_code == 202 and time.monotonic() < deadline:
                    await asyncio.sleep(3)
                    continue
                r.raise_for_status()
                if int(r.headers.get("content-length") or 0) > max_bytes:
                    raise ValueError("file too large")
                async for chunk in r.aiter_bytes(65536):
                    yield chunk
                return

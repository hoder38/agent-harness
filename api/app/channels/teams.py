"""Microsoft Teams via the Bot Framework Connector (§4b group bot): inbound JWT check, app token, replies, typing,
member lookup and picture download. Single-tenant Azure Bot (TEAMS_TENANT_ID); multi-tenant when it is empty."""
import logging
import time
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import quote, urlparse

import httpx
import jwt

from ..settings import get_settings

log = logging.getLogger(__name__)
OPENID_URL = "https://login.botframework.com/v1/.well-known/openidconfiguration"
ISSUER = "https://api.botframework.com"
SCOPE = "https://api.botframework.com/.default"
# Connector hosts the app token may be sent to (serviceUrl, inline picture contentUrl).
TOKEN_HOSTS = ("smba.trafficmanager.net", ".botframework.com", ".asm.skype.com")
MAX_TEXT = 4000
_keys: dict[str, Any] = {"at": 0.0, "keys": []}
_token: dict[str, Any] = {"at": 0.0, "value": ""}


def configured() -> bool:
    s = get_settings()
    return bool(s.teams_app_id and s.teams_app_password)


def trusted_host(url: str) -> bool:
    u = urlparse(url or "")
    host = (u.hostname or "").lower()
    return u.scheme == "https" and any(host == h.lstrip(".") or (h.startswith(".") and host.endswith(h))
                                       for h in TOKEN_HOSTS)


async def _signing_keys() -> list[dict]:
    if time.time() - _keys["at"] < 86400 and _keys["keys"]:
        return _keys["keys"]
    async with httpx.AsyncClient(timeout=10) as c:   # trust_env → egress proxy
        meta = (await c.get(OPENID_URL)).raise_for_status().json()
        keys = (await c.get(meta["jwks_uri"])).raise_for_status().json().get("keys") or []
    _keys.update(at=time.time(), keys=keys)
    return keys


async def verify(authorization: str | None, activity: dict[str, Any]) -> bool:
    """The Bot Connector's bearer token: RS256 by a current Bot Framework key endorsed for the activity's channel,
    issuer api.botframework.com, audience our app id, and the serviceUrl claim equal to the activity's."""
    s = get_settings()
    if not s.teams_app_id or not authorization or not authorization.startswith("Bearer "):
        return False
    token = authorization[7:]
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        key = next((k for k in await _signing_keys() if k.get("kid") == kid), None)
        if key is None:
            _keys["at"] = 0.0   # keys rotated: refetch on the next request
            return False
        if activity.get("channelId") not in (key.get("endorsements") or [activity.get("channelId")]):
            return False
        claims = jwt.decode(token, jwt.PyJWK(key).key, algorithms=["RS256"], audience=s.teams_app_id,
                            issuer=ISSUER, leeway=300)
    except (jwt.PyJWTError, httpx.HTTPError, ValueError, KeyError) as e:
        log.info("Teams token rejected: %s", type(e).__name__)
        return False
    return claims.get("serviceurl", claims.get("serviceUrl")) == activity.get("serviceUrl")


async def app_token() -> str:
    if _token["value"] and time.time() < _token["at"]:
        return _token["value"]
    s = get_settings()
    if not configured():
        raise RuntimeError("TEAMS_APP_ID / TEAMS_APP_PASSWORD not set")
    tenant = s.teams_tenant_id or "botframework.com"
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post(f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
                         data={"grant_type": "client_credentials", "client_id": s.teams_app_id,
                               "client_secret": s.teams_app_password, "scope": SCOPE})
        r.raise_for_status()
        data = r.json()
    _token.update(value=data["access_token"], at=time.time() + int(data.get("expires_in", 3600)) - 300)
    return _token["value"]


def _conv_url(service_url: str, conv_id: str) -> str:
    if not trusted_host(service_url):
        raise ValueError("untrusted serviceUrl")
    return f"{service_url.rstrip('/')}/v3/conversations/{quote(conv_id, safe='')}"


async def _call(method: str, url: str, payload: dict | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=15) as c:
        return await c.request(method, url, json=payload,
                               headers={"Authorization": f"Bearer {await app_token()}"})


async def send(service_url: str, conv_id: str, activity: dict[str, Any], reply_to: str | None = None) -> str:
    """Post an activity (a reply in the thread when `reply_to` is set); returns the new activity id."""
    url = _conv_url(service_url, conv_id) + "/activities" + (f"/{quote(reply_to, safe='')}" if reply_to else "")
    r = await _call("POST", url, activity)
    r.raise_for_status()
    try:
        return str((r.json() if r.content else {}).get("id") or "")
    except ValueError:
        return ""


async def typing(service_url: str, conv_id: str) -> None:
    try:
        await send(service_url, conv_id, {"type": "typing"})
    except Exception as e:
        log.info("Teams typing failed: %s", type(e).__name__)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def mention_activities(text: str, user: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Message activities: the first @mentions `user` ({id, name}); long answers split (≤ 5 messages)."""
    text = text.strip() or "(empty)"
    chunks = [text[i:i + MAX_TEXT] for i in range(0, len(text), MAX_TEXT)][:5]
    out: list[dict[str, Any]] = []
    for i, c in enumerate(chunks):
        a: dict[str, Any] = {"type": "message", "textFormat": "plain", "text": c}
        if i == 0 and user and user.get("id"):
            tag = f"<at>{_escape(user.get('name') or '成員')}</at>"
            a.update(textFormat="xml", text=f"{tag} {_escape(c)}",
                     entities=[{"type": "mention", "text": tag,
                                "mentioned": {"id": user["id"], "name": user.get("name") or "成員"}}])
        out.append(a)
    return out


async def is_member(service_url: str, conv_id: str, user_id: str) -> bool:
    """Whether `user_id` (Teams 29: id or Entra object id) is in the chat / the channel's team."""
    try:
        r = await _call("GET", _conv_url(service_url, conv_id.split(";")[0]) + f"/members/{quote(user_id, safe='')}")
    except (httpx.HTTPError, RuntimeError, ValueError) as e:
        log.info("Teams member lookup failed: %s", type(e).__name__)
        return False
    return r.status_code == 200


async def content(url: str, max_bytes: int) -> AsyncIterator[bytes]:
    """An inline picture (contentUrl on the connector / ASM host, read with the app token)."""
    if not trusted_host(url):
        raise ValueError("untrusted content host")
    async with httpx.AsyncClient(timeout=60, follow_redirects=False) as c:
        async with c.stream("GET", url, headers={"Authorization": f"Bearer {await app_token()}"}) as r:
            r.raise_for_status()
            if int(r.headers.get("content-length") or 0) > max_bytes:
                raise ValueError("file too large")
            got = 0
            async for chunk in r.aiter_bytes(65536):
                got += len(chunk)
                if got > max_bytes:
                    raise ValueError("file too large")
                yield chunk


"""Teams group bot (§4b, app/teams_group.py): Bot Framework token check, @mention cue, reply with @mention in the
thread, Teams settings (group_bot.channels.teams), owner membership, quotes, edits, deletes and pictures."""
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import line_group as lg
from app import teams_group as tg
from app.channels import teams
from app.models import RouterResult
from test_line_group import FakeLLM

CONV = "19:abc@thread.v2"
CID = "teams:" + CONV
SVC = "https://smba.trafficmanager.net/apac/"
BOT = "28:bot-app-id"


def act(mid, text=None, *, uid="29:alice", name="Alice", atype="message", mention=False, html=None,
        images=(), conv=CONV, ctype="groupChat", ts="2026-12-01T09:00:00Z"):
    a = {"type": atype, "id": str(mid), "timestamp": ts, "serviceUrl": SVC, "channelId": "msteams",
         "from": {"id": uid, "name": name}, "recipient": {"id": BOT, "name": "Pi醬"},
         "conversation": {"id": conv, "conversationType": ctype}, "attachments": [], "entities": []}
    if text is not None:
        a["text"] = text
    if mention:
        a["entities"].append({"type": "mention", "text": "<at>Pi醬</at>", "mentioned": {"id": BOT, "name": "Pi醬"}})
    if html is not None:
        a["attachments"].append({"contentType": "text/html", "content": html})
    a["attachments"] += [{"contentType": "image/*", "contentUrl": u} for u in images]
    return a


@pytest.fixture
def tbot(redis, monkeypatch, tmp_path):
    from app.settings import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "files_root", str(tmp_path))
    monkeypatch.setattr(s, "teams_owner_aad_id", "owner-oid")
    sent, typing, members = [], [], {"owner-oid"}

    async def send(service_url, conv_id, activity, reply_to=None):
        sent.append((service_url, conv_id, activity, reply_to))
        return f"B{len(sent)}"

    async def typ(service_url, conv_id):
        typing.append(conv_id)

    async def is_member(service_url, conv_id, user_id):
        return user_id in members

    async def content(url, max_bytes):
        yield b"png"

    async def extract_text(path, kind, arq):
        return "OCR 菜單 牛肉麵 180"

    async def route(r, text):
        return RouterResult(intent="chat", intent_confidence=1.0, source="jev", tier="local",
                            task_type="chitchat", needs_web=0.0)

    llm = FakeLLM([AIMessage("答案 <b>")])
    monkeypatch.setattr(teams, "send", send)
    monkeypatch.setattr(teams, "typing", typ)
    monkeypatch.setattr(teams, "is_member", is_member)
    monkeypatch.setattr(teams, "content", content)
    monkeypatch.setattr(lg, "extract_text", extract_text)
    monkeypatch.setattr(lg, "route", route)
    timeouts = []

    def make_llm(alias, ks, timeout_s=0):
        timeouts.append(timeout_s)
        return llm

    monkeypatch.setattr(lg, "make_llm", make_llm)

    class B:
        pass

    b = B()
    b.sent, b.typing, b.members, b.llm, b.timeouts, b.tmp = sent, typing, members, llm, timeouts, tmp_path

    async def send_act(a):
        await tg.handle(a, object())
        await lg.drain()

    b.send = send_act
    return b


async def _timeline(r):
    sid = await r.hget(lg._meta_key(CID), "sid")
    return sid, await lg.entries(r, CID, sid)


async def test_cue_replies_in_thread_with_mention_and_teams_settings(redis, tbot):
    await tbot.send(act(1, "午餐吃什麼"))
    assert tbot.sent == []
    await tbot.send(act(2, "<at>Pi醬</at> 剛剛說什麼", uid="29:bob", name="Bob", mention=True))
    (svc, conv, a, reply_to), = tbot.sent
    assert (svc, conv, reply_to) == (SVC, CONV, "2") and tbot.typing == [CONV]
    assert a["text"] == "<at>Bob</at> 答案 &lt;b&gt;" and a["textFormat"] == "xml"
    assert a["entities"] == [{"type": "mention", "text": "<at>Bob</at>", "mentioned": {"id": "29:bob", "name": "Bob"}}]
    system, context, q = tbot.llm.prompt("compose")
    assert "a Teams group chat" in system.content and "LINE" not in system.content
    assert context.content.startswith('<untrusted source="teams_group">') and "Alice: 午餐吃什麼" in context.content
    assert q.content == "剛剛說什麼"
    assert tbot.timeouts[0] == 90                       # group_bot.channels.teams.deadline_s
    _, es = await _timeline(redis)
    assert [(e["id"], e["type"], e["text"]) for e in es][-2:] == [("2", "text", "@Pi醬 剛剛說什麼"),
                                                                    ("B1", "bot", "答案 <b>")]
    assert lg.CHANNEL.get() == "line"                   # the Teams context did not leak


async def test_chats_without_the_owner_and_personal_chats_are_ignored(redis, tbot):
    tbot.members.clear()
    await tbot.send(act(1, "<at>Pi醬</at> hi", mention=True))
    await tbot.send(act(2, "<at>Pi醬</at> hi", mention=True, conv="a:1on1", ctype="personal"))
    assert tbot.sent == [] and await redis.hget(lg._meta_key(CID), "sid") is None
    assert await redis.get(f"lg:allow:teams:{CONV}") == "0"


async def test_quote_reply_edit_delete_and_picture(redis, tbot):
    await tbot.send(act(1, None, images=["https://us-api.asm.skype.com/v1/objects/x/views/imgo"]))
    await tbot.send(act(2, "第二則"))
    quote = ('<blockquote itemscope="" itemtype="http://schema.skype.com/Reply" itemid="1">'
             '<strong>Alice</strong><p>(圖片)</p></blockquote><p><at id="0">Pi醬</at> 這多少錢</p>')
    await tbot.send(act(3, "Pi醬 這多少錢", mention=True, html=quote))
    _, es = await _timeline(redis)
    pic = next(e for e in es if e["id"] == "1")
    assert pic["type"] == "image" and pic["text"] == "OCR 菜單 牛肉麵 180" and pic["status"] == "ok"
    cue = next(e for e in es if e["id"] == "3")
    assert cue["quoted"] == "1" and cue["q"] == "這多少錢" and cue["text"] == "@Pi醬 這多少錢"
    _, context, _ = tbot.llm.prompt("compose")
    assert "提問引用的訊息:" in context.content and "OCR 菜單" in context.content
    await tbot.send(act(2, "改過了", atype="messageUpdate", ts="2026-12-01T09:01:00Z"))
    await tbot.send(act(1, atype="messageDelete"))
    _, es = await _timeline(redis)
    assert next(e for e in es if e["id"] == "2")["text"] == "第二則" and "1" in [e["id"] for e in es]


async def test_edit_adding_the_mention_is_a_cue_once(redis, tbot):
    await tbot.send(act(1, "天氣"))
    await tbot.send(act(1, "<at>Pi醬</at> 天氣", atype="messageUpdate", mention=True, ts="2026-12-01T09:01:00Z"))
    await tbot.send(act(1, "<at>Pi醬</at> 天氣?", atype="messageUpdate", mention=True, ts="2026-12-01T09:02:00Z"))
    assert len(tbot.sent) == 1
    _, es = await _timeline(redis)
    assert es[0]["text"] == "天氣" and es[0]["q"] == "天氣"


def test_picture_token_only_goes_to_connector_hosts():
    assert teams.trusted_host("https://smba.trafficmanager.net/apac/v3/attachments/x")
    assert teams.trusted_host("https://us-api.asm.skype.com/v1/objects/x")
    assert not teams.trusted_host("https://evil.example/asm.skype.com")
    assert not teams.trusted_host("http://smba.trafficmanager.net/x")
    assert not teams.trusted_host("https://smba.trafficmanager.net.evil.example/x")


@pytest.fixture
def signer(monkeypatch):
    from app.settings import get_settings

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="k1", endorsements=["msteams"])

    async def keys():
        return [jwk]

    monkeypatch.setattr(teams, "_signing_keys", keys)
    monkeypatch.setattr(get_settings(), "teams_app_id", "app-id")
    monkeypatch.setattr(get_settings(), "teams_app_password", "pw")

    def sign(**over):
        claims = {"iss": teams.ISSUER, "aud": "app-id", "exp": int(time.time()) + 600, "serviceurl": SVC, **over}
        return "Bearer " + jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})

    return sign


async def test_verify_checks_audience_issuer_service_url_and_endorsement(signer):
    a = act(1, "x")
    assert await teams.verify(signer(), a)
    assert not await teams.verify(signer(aud="other"), a)
    assert not await teams.verify(signer(iss="https://evil"), a)
    assert not await teams.verify(signer(serviceurl="https://smba.trafficmanager.net/evil/"), a)
    assert not await teams.verify(signer(), {**a, "channelId": "webchat"})
    assert not await teams.verify(None, a)


def test_endpoint_rejects_bad_tokens_and_is_off_unconfigured(signer, monkeypatch):
    from app.main import app
    from app.routes import teams as route
    from app.settings import get_settings

    handled = []

    async def handle(a, arq=None):
        handled.append(a["id"])

    monkeypatch.setattr(route.teams_group, "handle", handle)
    app.state.arq = None
    c = TestClient(app)
    assert c.post("/teams/messages", json=act(1, "x"), headers={"Authorization": signer(aud="x")}).status_code == 401
    assert c.post("/teams/messages", json=act(2, "x"), headers={"Authorization": signer()}).status_code == 200
    assert handled == ["2"]
    monkeypatch.setattr(get_settings(), "teams_app_id", "")
    assert c.post("/teams/messages", json=act(3, "x"), headers={"Authorization": signer()}).status_code == 503

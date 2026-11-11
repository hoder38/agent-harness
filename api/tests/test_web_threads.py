import pytest
from fastapi import HTTPException

from app.routes.web import _public_tid, _thread_id, _thread_title


def test_line_alias_maps_to_owner_thread_and_back():
    assert _thread_id("line") == "line:Uowner:2"
    assert _public_tid("line:Uowner") == "line"
    assert _thread_id("wabc") == "web:wabc"
    assert _public_tid("web:wabc") == "wabc"
    with pytest.raises(HTTPException):
        _thread_id("line:Uother")


def test_thread_title_strips_override_and_whitespace():
    assert _thread_title("web:w1", "/local  Search the web\nfor news") == "Search the web for news"
    assert _thread_title("web:w1", None) == "(untitled)"
    assert _thread_title("line:Uowner", "hi") == "LINE"


def test_empty_reply_after_tool_shows_tool_result():
    from app.routes.web import _fill_empty_replies
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": ["add_todo"]},
            {"role": "tool", "name": "add_todo", "content": "Added todo #1"}, {"role": "assistant", "content": ""}]
    _fill_empty_replies(msgs)
    assert msgs[1]["content"] == "" and msgs[3]["content"] == "Added todo #1"


async def test_owner_marks_a_thread_private_one_way(redis):
    from app import state
    from app.routes.web import PrivateBody, set_thread_private

    assert (await set_thread_private("w1", PrivateBody(private=False), "owner"))["private"] is False
    assert (await set_thread_private("w1", PrivateBody(private=True), "owner"))["private"] is True
    assert await state.is_thread_private(redis, "web:w1")
    with pytest.raises(HTTPException) as e:
        await set_thread_private("w1", PrivateBody(private=False), "owner")
    assert e.value.status_code == 409
    with pytest.raises(HTTPException):
        await set_thread_private("line", PrivateBody(private=True), "owner")


def test_each_runs_final_reply_carries_its_run_id_and_rating():
    from app.routes.web import _tag_runs
    msgs = [{"id": "r1", "role": "user", "content": "q"}, {"id": "clarify-r1-1", "role": "assistant", "content": "which?"},
            {"id": "reply-r2-1", "role": "user", "content": "a"}, {"id": "x", "role": "assistant", "content": "", "tool_calls": ["t"]},
            {"id": "answer-r2-1", "role": "assistant", "content": "A"},
            {"id": "r3", "role": "user", "content": "q3"}, {"id": "answer-r3-0", "role": "assistant", "content": "B"}]
    _tag_runs(msgs, {"r3": {"polarity": -1, "comment": "wrong"}})
    assert [(m.get("run_id"), m.get("feedback")) for m in msgs if m["role"] == "assistant"] == [
        (None, None), (None, None), ("r2", None), ("r3", "down")]


async def test_feedback_is_stored_for_the_owners_runs_only(monkeypatch):
    from app import db
    from app.routes.web import FeedbackBody, put_feedback
    stored = []

    async def run_thread(run_id):
        return {"r1": "web:w1", "r9": "line:Ustranger"}.get(run_id)

    async def set_feedback(*a):
        stored.append(a)

    monkeypatch.setattr(db, "run_thread", run_thread)
    monkeypatch.setattr(db, "set_feedback", set_feedback)
    await put_feedback("r1", FeedbackBody(polarity="down", comment=" 第5題錯 "), "owner")
    await put_feedback("r1", FeedbackBody(polarity="up", comment="ignored"), "owner")
    await put_feedback("r1", FeedbackBody(polarity=None), "owner")
    assert stored == [("r1", "web:w1", -1, "第5題錯"), ("r1", "web:w1", 1, ""), ("r1", "web:w1", None, "")]
    for rid in ("r9", "nope"):
        with pytest.raises(HTTPException) as e:
            await put_feedback(rid, FeedbackBody(polarity="up"), "owner")
        assert e.value.status_code == 404

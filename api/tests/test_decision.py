"""decide() — one or more cases per rule in §7."""
import pytest

from app.decision import decide
from app.models import AttachmentRef, Budget, Gate0Result, Job, RouterResult

NO_BUDGET = Budget(spend_usd={"openai": 0, "anthropic": 0}, limits_usd={"openai": 5, "anthropic": 5})


def job(**kw):
    return Job(**{"channel": "web", "user_id": "owner", "thread_id": "web:t", "text": "hi", "dedupe_key": "k", **kw})


def g0(private=False, override=None):
    return Gate0Result(text="hi", redacted_text="hi", override=override, privacy_tag="PRIVATE" if private else "NORMAL")


def rr(**kw):
    return RouterResult(**{"intent": "chat", "intent_confidence": 0.95, "tier": "local", "source": "jev", **kw})


def d(policy, j=None, g=None, r=None, gpu="FREE", budget=NO_BUDGET, ks="off"):
    return decide(j or job(), g or g0(), r or rr(), gpu, budget, policy, killswitch=ks)


def test_default_follows_router(policy):
    out = d(policy, r=rr(intent="assistant", tier="cloud_fast"))
    assert (out.route, out.model, out.queue, out.risky) == ("assistant", "cloud_fast", "interactive", False)


# 1. override
def test_override_local_beats_router_tier(policy):
    assert d(policy, g=g0(override="local"), r=rr(tier="cloud_strong", code_multi=0.9)).model == "local"


def test_override_cloud_upgrades_local(policy):
    assert d(policy, j=job(override="cloud")).model == "cloud_fast"


def test_override_code_forces_coding_route(policy):
    out = d(policy, g=g0(override="code"), r=rr(intent_confidence=0.2))
    assert out.route == "coding" and out.queue == "coding"


def test_override_research_runs_chat_on_the_research_model(policy):
    pol = {**policy, "research": {"enabled": True, "model": "cloud_fast"}}
    out = d(pol, g=g0(override="research"), r=rr(intent="assistant", intent_confidence=0.2, ambiguous=0.9))
    assert (out.tier, out.route, out.model, out.tier_note) == ("research", "chat", "cloud_fast", None)


@pytest.mark.parametrize("case,note", [("disabled", "disabled"), ("line", "line"), ("private", "private"),
                                       ("killswitch", "local"), ("local_only", "local")])
def test_override_research_falls_back_to_chat_with_a_note(policy, case, note):
    pol = {**policy, "research": {"enabled": case != "disabled", "model": "cloud_fast"}}
    j = job(channel="line") if case == "line" else job()
    g = (Gate0Result(text="hi", redacted_text="hi", override="research", local_only=True) if case == "local_only"
         else g0(private=case == "private", override="research"))
    out = d(pol, j=j, g=g, ks="cloud" if case == "killswitch" else "off")
    assert (out.tier, out.tier_note) == ("chat", note)


# 2. PRIVATE
def test_private_forces_local_even_with_cloud_override(policy):
    out = d(policy, j=job(override="cloud"), g=g0(private=True), r=rr(tier="cloud_strong"))
    assert out.model == "local" and out.private


def test_private_gaming_interactive_uses_cpu(policy):
    assert d(policy, g=g0(private=True), gpu="GAMING").model == "local_cpu"


def test_private_gaming_background_defers(policy):
    out = d(policy, j=job(mode="background"), g=g0(private=True), gpu="GAMING")
    assert out.route == "defer" and out.queue == "background"


# 1b. private pattern/source in one message → local for that message, thread stays normal
def test_local_only_message_beats_cloud_override_but_is_not_private(policy):
    g = Gate0Result(text="hi", redacted_text="hi", local_only=True)
    out = d(policy, j=job(override="cloud"), g=g, r=rr(tier="cloud_strong"))
    assert out.model == "local" and not out.private
    out = d(policy, g=Gate0Result(text="hi", redacted_text="hi", override="code", local_only=True))
    assert out.route == "chat" and out.model == "local"


# 3. confidence: ambiguous → clarify on a local model, no tier bump
@pytest.mark.parametrize("conf", [0.3, 0.6])
def test_ambiguous_clarifies_on_local_even_if_router_wants_cloud(policy, conf):
    out = d(policy, r=rr(intent_confidence=conf, tier="cloud_strong", code_multi=0.9))
    assert (out.route, out.model) == ("clarify", "local")


@pytest.mark.parametrize("gpu", ["BUSY", "GAMING"])
def test_ambiguous_with_gpu_busy_clarifies_on_cpu_not_cloud(policy, gpu):
    out = d(policy, r=rr(intent_confidence=0.6, tier="cloud_fast"), gpu=gpu)
    assert (out.route, out.model) == ("clarify", "local_cpu")


def test_ambiguous_with_cloud_override_keeps_cloud(policy):
    out = d(policy, j=job(override="cloud"), r=rr(intent_confidence=0.6, tier="cloud_strong"))
    assert (out.route, out.model) == ("clarify", "cloud_strong")


def test_ambiguous_signal_clarifies_even_with_confident_intent(policy):
    out = d(policy, r=rr(intent_confidence=0.98, ambiguous=0.8, tier="cloud_fast"))
    assert (out.route, out.model) == ("clarify", "local")
    assert d(policy, r=rr(intent_confidence=0.98, ambiguous=0.3)).route == "chat"


def test_confident_follows_router_tier(policy):
    assert d(policy, r=rr(intent_confidence=0.85, tier="cloud_strong")).model == "cloud_strong"


def test_clarify_cap_answers_with_router_tier(policy):
    out = decide(job(), g0(), rr(intent_confidence=0.6, tier="cloud_fast"), "FREE", NO_BUDGET, policy,
                 clarify_rounds=policy["clarify"]["max_rounds"])
    assert (out.route, out.model) == ("chat", "cloud_fast")
    assert any("assumptions" in x for x in out.reasons)


def test_attachments_are_never_clarified(policy):
    out = d(policy, j=job(attachments=[AttachmentRef(id="a", kind="image")]), r=rr(intent_confidence=0.5))
    assert out.route == "chat" and any("attachments are the subject" in x for x in out.reasons)


# 4. heavy
@pytest.mark.parametrize("field", ["code_multi", "long_ctx"])
def test_heavy_goes_strong(policy, field):
    assert d(policy, r=rr(**{field: 0.9})).model == "cloud_strong"


def test_heavy_with_strong_budget_exceeded_goes_fast(policy):
    b = Budget(spend_usd={"anthropic": 9}, limits_usd={"openai": 5, "anthropic": 5})
    assert d(policy, r=rr(code_multi=0.9), budget=b).model == "cloud_fast"


# 5. GPU busy
@pytest.mark.parametrize("gpu", ["BUSY", "GAMING"])
def test_gpu_busy_offloads_local_to_cloud(policy, gpu):
    assert d(policy, gpu=gpu).model == "cloud_fast"


def test_local_override_while_gaming_uses_cpu(policy):
    assert d(policy, g=g0(override="local"), gpu="GAMING").model == "local_cpu"


# 6. LINE
def test_line_avoids_cloud_strong(policy):
    assert d(policy, j=job(channel="line"), r=rr(tier="cloud_strong")).model == "cloud_fast"


def test_line_is_chat_only(policy):
    for intent in ("coding", "assistant"):
        assert d(policy, j=job(channel="line"), r=rr(intent=intent)).route == "chat"
    assert d(policy, j=job(channel="web"), r=rr(intent="coding")).route == "coding"
    assert d(policy, j=job(channel="line"), r=rr(ambiguous=0.9)).route == "clarify"   # only the router asks


# 7. background budget
def test_background_strict_budget(policy):
    b = Budget(spend_usd={"anthropic": 3}, limits_usd={"openai": 5, "anthropic": 5})  # 60% ≥ 50%
    assert d(policy, j=job(mode="background"), r=rr(tier="cloud_strong"), budget=b).model == "cloud_fast"
    assert d(policy, j=job(mode="interactive"), r=rr(tier="cloud_strong"), budget=b).model == "cloud_strong"


# 8. budget / kill switch
def test_budget_exceeded_downgrades(policy):
    b = Budget(spend_usd={"openai": 6}, limits_usd={"openai": 5, "anthropic": 5})
    out = d(policy, r=rr(tier="cloud_fast"), budget=b)
    assert out.model == "local" and any("budget exceeded" in x for x in out.reasons)


def test_strong_budget_exceeded_falls_to_fast(policy):
    b = Budget(spend_usd={"anthropic": 6}, limits_usd={"openai": 5, "anthropic": 5})
    assert d(policy, r=rr(tier="cloud_strong"), budget=b).model == "cloud_fast"


@pytest.mark.parametrize("ks", ["cloud", "all"])
def test_killswitch_blocks_cloud_even_with_override(policy, ks):
    assert d(policy, j=job(override="cloud"), r=rr(tier="cloud_strong"), ks=ks).model == "local"
    assert d(policy, r=rr(tier="cloud_fast"), ks=ks, gpu="GAMING").model == "local_cpu"


# 9. heavy media
def test_video_goes_background(policy):
    out = d(policy, j=job(attachments=[AttachmentRef(id="a", kind="video")]))
    assert out.queue == "background"


# 10. risky
def test_risky_flag(policy):
    assert d(policy, r=rr(risky=0.7)).risky
    assert not d(policy, r=rr(risky=0.3)).risky


# 3b. unsure task type → confirm with the owner (only when a pipeline-changing type is in the top 2)
@pytest.mark.parametrize("probs,want", [
    ({"advice": 0.55, "shopping": 0.40, "factual": 0.05}, ["advice", "shopping"]),   # top-2 too close
    ({"shopping": 0.65, "advice": 0.10}, ["shopping", "advice"]),                     # top too low
    ({"advice": 0.90, "shopping": 0.08}, []),                                         # clear
    ({"advice": 0.50, "factual": 0.45, "shopping": 0.05}, []),                        # same pipeline either way
])
def test_unsure_task_type_is_confirmed(policy, probs, want):
    top = max(probs, key=probs.get)
    out = d(policy, r=rr(task_type=top, task_probs=probs))
    assert out.confirm_task == want and out.task_type == top


def test_single_probability_router_confirms_only_its_own_shopping_pick(policy):
    assert d(policy, r=rr(task_type="shopping", task_probs={"shopping": 0.6})).confirm_task == ["shopping", "advice"]
    assert d(policy, r=rr(task_type="advice", task_probs={"advice": 0.6})).confirm_task == []


def test_task_type_not_confirmed_when_private_resuming_or_coding(policy):
    r = rr(task_type="advice", task_probs={"advice": 0.5, "shopping": 0.5})
    assert d(policy, g=g0(private=True), r=r).confirm_task == []
    assert decide(job(), g0(), r, "FREE", NO_BUDGET, policy, resuming=True).confirm_task == []
    assert d(policy, r=r.model_copy(update={"intent": "coding"})).confirm_task == []
    pic = job(attachments=[AttachmentRef(id="a", kind="image")])
    out = d(policy, j=pic, r=rr(task_type="shopping", task_probs={"shopping": 0.42, "factual": 0.41}))
    assert out.confirm_task == [] and out.task_type == "factual"
    assert "3b: not asked (attachments) → factual" in out.reasons


# 1a. disabled routes
@pytest.mark.parametrize("r, g", [(rr(intent="assistant"), None), (rr(intent="coding"), None), (rr(), g0(override="code"))])
def test_disabled_route_goes_to_chat(policy, r, g):
    pol = {**policy, "routes": {"disabled": ["assistant", "coding"]}}
    out = d(pol, r=r, g=g)
    assert (out.route, out.queue) == ("chat", "interactive")


def test_shopping_off_never_confirms_shopping(policy):
    r = rr(task_type="shopping", task_probs={"shopping": 0.5, "advice": 0.45})
    assert d(policy, r=r).confirm_task
    assert d({**policy, "shopping": {"enabled": False}}, r=r).confirm_task == []

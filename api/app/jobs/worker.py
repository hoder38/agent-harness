"""L7/L8: arq tasks — execute one run of the grounded graph (§12a; ReAct when disabled) and stream events (§8)."""
import asyncio
import contextlib
import logging
import re
import time
from typing import Any

import openai
from arq import Retry
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from .. import config, db, history, inbox, media, state, verify
from ..channels import line
from ..graphs.coding import build_coding_graph
from ..graphs.grounded import SKIP, NextStepFilter, build_grounded_graph
from ..graphs.main import build_graph, system_prompt
from ..llm.client import CloudBlocked, make_llm
from ..models import LOCAL_MODELS, Decision, Job
from ..telemetry import setup_tracing
from ..tools import for_attachments, narrow_for_intent, required_tool, tools_for
from ..tools.sandbox import SandboxClient, coding_config
from . import memory_jobs
from .alerts import check_budget, send_alert

log = logging.getLogger(__name__)

TRANSIENT = (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError)
CANCEL_POLL_S = 0.25
_CJK = re.compile(r"[\u3400-\u9fff]")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""


async def startup(ctx: dict[str, Any]) -> None:
    logging.basicConfig(level=logging.INFO)
    # The arq CLI already gives the "arq" logger its own handler; without this every job line is printed twice.
    logging.getLogger("arq").propagate = False
    setup_tracing("agent-worker")
    pool = await db.open_db()
    saver = AsyncPostgresSaver(conn=pool)
    await saver.setup()
    ctx["checkpointer"] = saver


async def shutdown(ctx: dict[str, Any]) -> None:
    await db.close_db()


async def _requeue(ctx: dict[str, Any], payload: dict[str, Any], queue: str, defer_s: float) -> None:
    await ctx["redis"].enqueue_job(
        "run_agent", payload, _job_id=f"{payload['run_id']}:{int(time.time())}",
        _queue_name=queue, _defer_by=defer_s,
    )


async def _deliver_line(job: Job, decision: Decision, delivery: dict[str, Any], text: str, pol: dict,
                        notice: str | None = None, quick: list[str] | None = None) -> None:
    to = delivery.get("line_user_id")
    if not to:
        return
    ex = pol.get("executor", {})
    if decision.private:
        text = notice or ex.get("private_line_notice", "🔒 Private answer: open the web app.")
        quick = None
    text = text[: int(ex.get("line_max_chars", 4500))]
    try:
        how = await line.deliver(to, text, delivery.get("reply_token"), delivery.get("reply_ts"),
                                 float(ex.get("line_reply_token_ttl_s", 50)), quick=quick)
    except Exception:
        log.exception("LINE delivery failed")
        return
    if how == "dropped":
        from . import alerts
        await alerts.send_alert(f"line:dropped:{job.thread_id}", "A LINE answer missed the reply window and was "
                                "dropped (no push).")


def _line_budget(job: Job, delivery: dict[str, Any], ex: dict[str, Any]) -> float | None:
    """Seconds left for a LINE turn to answer inside the reply window (§19); None = no deadline."""
    if job.channel != "line" or not delivery.get("reply_token") or not delivery.get("reply_ts"):
        return None
    return float(delivery["reply_ts"]) + float(ex.get("line_deadline_s", 35)) - time.time()


# §12d research tier: progress shown on the web while the verify-mode graph runs (it takes 1-3 minutes)
RESEARCH_STEPS = {"research": "🔍 搜尋並閱讀來源 / searching and reading sources",
                  "compose": "📝 根據來源整理答案 / writing the answer from the sources"}
TIER_NOTES = {
    "zh": {"disabled": "研究模式未開啟", "line": "研究模式只在網頁版提供", "private": "私密對話只用本機模型，無法上網查證",
           "local": "目前無法使用雲端模型"},
    "en": {"disabled": "research mode is off", "line": "research mode is only on the web",
           "private": "private threads stay on the local model without the web", "local": "no cloud model right now"},
}


def _tier_note(why: str, text: str) -> str:
    if _CJK.search(text or ""):
        return f"（/research 無法使用：{TIER_NOTES['zh'].get(why, why)}；以下是一般回答。）"
    return f"(/research not available: {TIER_NOTES['en'].get(why, why)}; here is a normal answer.)"


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def research_policy(pol: dict[str, Any]) -> dict[str, Any]:
    """The policy a research turn runs with: `research.grounding` / `tool_limits` / `answer_style` over chat's."""
    rcfg = pol.get("research") or {}
    return _deep_merge(pol, {k: rcfg[k] for k in ("grounding", "tool_limits", "answer_style")
                             if isinstance(rcfg.get(k), dict)})


def local_rewriter(model: str, gpu: str, ks: Any) -> Any:
    """Cloud turn on a free GPU: the request rewrite runs on the local Qwen (~0.7 s vs ~4 s on cloud)."""
    return make_llm("local", ks) if model not in LOCAL_MODELS and gpu == "FREE" else None


def _use_grounded(pol: dict[str, Any]) -> bool:
    return bool((pol.get("grounding") or {}).get("enabled"))


def _private_line_notice(messages: list[Any]) -> str:
    """What a PRIVATE LINE turn actually did, from this turn's tool results. No content, no links.

    The owner cannot see the answer on LINE, so the notice says whether a todo or calendar change really happened,
    or that the assistant is asking a question that must be answered on the web."""
    lines: list[str] = []
    final = ""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and not final and not m.tool_calls:
            final = _text(m.content)
        if not isinstance(m, ToolMessage):
            continue
        t, name = _text(m.content), m.name or ""
        if name == "add_todo":
            lines.append("✅ 已新增待辦,請到 Todos 查看" if t.startswith("Added todo") else
                         "ℹ️ 這筆待辦先前已新增,請到 Todos 查看" if t.startswith("Already added") else
                         "⚠️ 待辦沒有新增,請用明確的日期或時間重傳")
        elif name == "complete_todo":
            lines.append("✅ 已完成待辦,請到 Todos 查看" if t.startswith("Done") else "⚠️ 找不到該待辦")
        elif name in ("add_event", "delete_event"):
            lines.append("📥 行事曆變更已提出但尚未生效,請到 Inbox 按核准"
                         if t.startswith("Proposed") or t.startswith("Already waiting")
                         else "⚠️ 行事曆變更沒有提出,請補上明確的時間(例如 明天 15:00)後重傳")
        elif name == "list_events":
            lines.append("🔒 已查詢行事曆,內容為私人,請到網頁查看")
        elif name == "list_todos":
            lines.append("🔒 已查詢待辦,內容為私人,請到網頁查看")
    if lines:
        return "\n".join(dict.fromkeys(reversed(lines)))
    if re.search(r"[?？]", final):
        return "❓ 助理有問題要問你,內容為私人,請到網頁回覆。這次沒有新增或修改任何資料。"
    return "🔒 回覆含私人內容,不經 LINE,請到網頁查看。這次沒有新增或修改待辦、行事曆。"


def _tool_fallback(messages: list[Any]) -> str:
    """Local models sometimes end a tool run with an empty message. Our tools return readable one-liners
    ("Added todo #6: ..."), so reply with the last tool result of this turn instead of nothing."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, ToolMessage) and (t := _text(m.content).strip()):
            return t
    return ""


def _gaming_model(decision: Decision, ks: str) -> str:
    """Model for a run that would use the GPU while GAMING (§11); "defer" = wait for the GPU."""
    if decision.private:
        return "local_cpu" if decision.queue == "interactive" else "defer"
    return "cloud_fast" if ks == "off" else "local_cpu"


async def _defer(r, run_id: str, payload: dict[str, Any], queue: str, reason: str) -> dict[str, Any]:
    await state.defer_job(r, run_id, payload, queue)
    await state.set_run_meta(r, run_id, status="deferred")
    await state.emit(r, run_id, "status", {"status": "deferred", "reason": reason})
    return {"status": "deferred"}


async def _graph_input(graph, cfg: dict, payload: dict[str, Any], job: Job, decision: Decision, model: str,
                       grounded: bool) -> Any:
    """New turn, resume of a pending clarify, or continuation of this run after a retry/requeue."""
    run_id = payload["run_id"]
    snap = await graph.aget_state(cfg)
    vals = snap.values or {}
    mine = vals.get("run_id") == run_id or any(getattr(m, "id", None) == run_id for m in vals.get("messages", []))
    if snap.next and not snap.interrupts and mine:
        return None
    resume = payload.get("resume")
    if grounded and resume and snap.interrupts:
        return Command(resume=resume.get("value") or SKIP,
                       update={"run_id": run_id, "model": model, "private": decision.private, "channel": job.channel,
                               "answer_task_type": decision.task_type})
    msg = HumanMessage(payload["text"], id=run_id)
    if not grounded:
        return {"messages": [msg]}
    return {"messages": [msg], "run_id": run_id, "thread_id": job.thread_id, "channel": job.channel,
            "private": decision.private, "model": model, "force_clarify": decision.route == "clarify",
            "no_clarify": False, "task_type": decision.task_type, "needs_web": decision.needs_web, "news": decision.news, "confirm_task": decision.confirm_task,
            "correction": payload.get("correction"), "feedback": decision.feedback, "tier": decision.tier,
            "attachments": bool(job.attachments),
            "images": [a.id for a in job.attachments if a.kind == "image"]}


async def _turn_start(graph, cfg: dict, inp: Any) -> dict[str, Any]:
    """Where this turn started, so a verify escalation can re-run it from there (§12 L9)."""
    snap = await graph.aget_state(cfg)
    return {"ckpt": (snap.config or {}).get("configurable", {}).get("checkpoint_id"),
            "kind": "resume" if isinstance(inp, Command) else "input"}


async def _escalation_input(graph, cfg: dict, start: dict[str, Any], payload: dict[str, Any], job: Job,
                            decision: Decision, model: str, grounded: bool) -> tuple[Any, dict]:
    """Fork the thread at the turn's start: the failed answer drops out of the history (§12 L9)."""
    ckpt = start.get("ckpt")
    if ckpt is None:  # the turn started a new thread: fork from its first checkpoint
        async for snap in graph.aget_state_history(cfg):
            ckpt = snap.config["configurable"].get("checkpoint_id")
    run_cfg = ({**cfg, "configurable": {**cfg["configurable"], "checkpoint_ns": "", "checkpoint_id": ckpt}}
               if ckpt else cfg)
    run_id = payload["run_id"]
    if start.get("kind") == "resume":
        run_cfg = await graph.aupdate_state(run_cfg, {"run_id": run_id, "model": model, "no_clarify": True,
                                                     "skip_clarify": True})
        return Command(resume=(payload.get("resume") or {}).get("value") or SKIP), run_cfg
    msg = HumanMessage(payload["text"], id=run_id)
    if not grounded:
        return {"messages": [msg]}, run_cfg
    return {"messages": [msg], "run_id": run_id, "thread_id": job.thread_id, "channel": job.channel,
            "private": decision.private, "model": model, "force_clarify": False, "no_clarify": True,
            "task_type": decision.task_type, "needs_web": decision.needs_web, "news": decision.news, "confirm_task": None, "correction": payload.get("correction"),
            "feedback": decision.feedback, "tier": decision.tier,
            "attachments": bool(job.attachments),
            "images": [a.id for a in job.attachments if a.kind == "image"]}, run_cfg


def _strip_echo(final: str, vals: dict[str, Any]) -> str:
    line = ((vals.get("answer") or {}).get("understood") or "")
    return final[len(line):].strip() if line and final.startswith(line) else final


def _line_question(q: dict[str, Any], zh: bool) -> str:
    text = str(q.get("question") or "")
    text += "".join(f"\n{i}. {o}" for i, o in enumerate(q.get("options") or [], 1))
    return text + ("\n\n（回覆答案，或傳 /skip 讓我自行假設）" if zh else "\n\n(Reply with your answer, or /skip to let me assume.)")


async def run_agent(ctx: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    r = state.get_redis()
    pol = config.policy()
    run_id: str = payload["run_id"]
    job = Job(**payload["job"])
    decision = Decision(**payload["decision"])
    delivery: dict[str, Any] = payload.get("delivery") or {}
    meta = await state.get_run_meta(r, run_id) or {}
    queue = meta.get("queue", "arq:interactive")

    if await state.is_cancelled(r, run_id):
        await state.emit(r, run_id, "cancelled", {"reason": "cancelled before start"})
        return {"status": "cancelled"}

    ks = await state.get_killswitch(r)
    if ks == "all" and decision.queue != "interactive":
        await state.emit(r, run_id, "status", {"status": "paused", "reason": "killswitch=all"})
        await _requeue(ctx, payload, queue, float(pol.get("defer_recheck_s", 300)))
        return {"status": "paused"}

    gpu = await state.get_gpu_state(r)
    route = decision.route
    if route == "defer":
        if gpu == "GAMING":
            return await _defer(r, run_id, payload, queue, "PRIVATE job waits for GPU FREE")
        route = payload.get("intent") or "chat"
        decision.reasons.append("defer: GPU free again → running locally")

    model = payload.get("model") or decision.model
    if model not in LOCAL_MODELS and ks in ("cloud", "all"):
        model = "local_cpu" if gpu == "GAMING" else "local"
        decision.reasons.append(f"worker: killswitch={ks} → {model}")
        await state.emit(r, run_id, "decision", {**decision.model_dump(), "model": model})
    if model == "local" and gpu == "GAMING":  # queued before the game started
        alt = _gaming_model(decision, ks)
        if alt == "defer":
            return await _defer(r, run_id, payload, queue, "GPU is GAMING: PRIVATE background job waits")
        model = alt
        decision.reasons.append(f"worker: GPU GAMING → {model}")
        await state.emit(r, run_id, "decision", {**decision.model_dump(), "model": model})

    await state.set_run_meta(r, run_id, status="running", model=model)
    ex = pol.get("executor", {})
    gov = pol.get("gpu_governor") or {}
    coding = route == "coding"
    # the assistant route needs its own tools (todos), which the grounded graph does not have
    grounded = _use_grounded(pol) and not coding and route != "assistant"
    usage = {"input": 0, "output": 0}
    streamed = False
    cancelled = False
    gaming_stop = False
    asked: dict[str, Any] | None = None
    started = time.monotonic()
    required: str | None = None
    escalate: dict[str, Any] = payload.get("escalate") or {}
    too_late = False
    deadline = None
    research = False
    tier_note = decision.tier_note
    if grounded:
        research = decision.tier == "research"
        if not research and payload.get("resume"):
            # the owner answered a research turn's question: it carries on as research
            peek = await build_grounded_graph(None, policy=pol, checkpointer=ctx["checkpointer"]).aget_state(
                {"configurable": {"thread_id": job.thread_id}})
            if (peek.values or {}).get("tier") == "research" and peek.interrupts:
                research = True
                if ks == "off":
                    model = (pol.get("research") or {}).get("model", "cloud_fast")
        if research and model in LOCAL_MODELS:
            research, tier_note = False, "local"
            decision.reasons.append("worker: research → chat (local model)")
        decision.tier = "research" if research else "chat"
    try:
        llm = make_llm(model, ks)
        max_turns = int(ex.get("max_history_turns", 20))
        summary = None if coding else await history.load(job.thread_id, private=decision.private)
        if coding:
            async def notify(text: str) -> None:
                await state.emit(r, run_id, "token", text)

            async def is_cancelled() -> bool:
                return await state.is_cancelled(r, run_id)

            graph = build_coding_graph(SandboxClient(), config=coding_config(), notify=notify,
                                       cancelled=is_cancelled, checkpointer=ctx["checkpointer"])
            answer_nodes: set[str] = set()
        elif grounded:
            rewriter = local_rewriter(model, gpu, ks)
            graph = build_grounded_graph(llm, policy=research_policy(pol) if research else pol,
                                         checkpointer=ctx["checkpointer"], max_turns=max_turns,
                                         summary=summary, rewriter=rewriter)
            answer_nodes = {"compose"}
        else:
            tools = tools_for(route, private=decision.private)
            owner_text = media.strip_blocks(payload["text"])   # = the text unless files are attached
            if owner_text != payload["text"].strip():
                tools = for_attachments(tools, owner_text)
            tools = narrow_for_intent(tools, owner_text)
            need = required_tool(tools, owner_text)
            required = need
            graph = build_graph(
                llm, tools,
                system=system_prompt(route, job.channel, model, web=any(t.name == "fetch_page" for t in tools)),
                max_turns=min(max_turns, int(ex.get("assistant_history_turns", 8))) if route == "assistant" else max_turns,
                drop_old_tools=route == "assistant",
                require_tool=need,
                summary=summary,
                tool_limits={k: int(v) for k, v in (pol.get("tool_limits") or {}).items()},
                checkpointer=ctx["checkpointer"],
            )
            answer_nodes = {"agent"}
        cfg = {
            "configurable": {"thread_id": job.thread_id},
            "recursion_limit": int(ex.get("recursion_limit", 25)),
            "run_name": f"run:{route}",
            "metadata": {"run_id": run_id, "route": route, "model": model, "channel": job.channel},
            "tags": [route, model, job.channel],
        }
        run_cfg = cfg
        if escalate and meta.get("verify_start"):
            inp, run_cfg = await _escalation_input(graph, cfg, meta["verify_start"], payload, job, decision, model,
                                                   grounded)
        else:
            inp = await _graph_input(graph, cfg, payload, job, decision, model, grounded or coding)
            if inp is not None and not coding and "verify_start" not in meta:
                await state.set_run_meta(r, run_id, verify_start=await _turn_start(graph, cfg, inp))
                meta["verify_start"] = True
        if coding and isinstance(inp, dict):
            inp["killswitch"] = ks
        sem = (state.GpuSemaphore(r, int(pol.get("gpu_concurrency", 2)))
               if model == "local" and not coding else contextlib.nullcontext())
        short_s = float(gov.get("inflight_short_s", 20))
        last_check = 0.0
        stream_id = None
        echo = ""  # "我理解為：…" line from the grounded compose node, sent before each (re)written answer
        hold = NextStepFilter()  # the next-steps block after compose's answer is never streamed (§12d)
        async with asyncio.timeout(_line_budget(job, delivery, ex)) as deadline, sem:
            async for mode, data in graph.astream(inp, run_cfg, stream_mode=["messages", "updates", "custom"]):
                now = time.monotonic()
                if now - last_check > CANCEL_POLL_S:
                    last_check = now
                    if await state.is_cancelled(r, run_id):
                        cancelled = True
                        break
                    if (model == "local" and not coding and now - started > short_s
                            and await state.get_gpu_state(r) == "GAMING"):
                        gaming_stop = True  # long local run: hand the GPU back (§11)
                        break
                if mode == "updates":
                    if isinstance(data, dict) and data.get("__interrupt__"):
                        asked = dict(data["__interrupt__"][0].value or {})
                    elif research and isinstance(data, dict):
                        nxt = {"resolve_request": "research", "research": "compose"}
                        if (step := RESEARCH_STEPS.get(nxt.get(next(iter(data), ""), ""))):
                            await state.emit(r, run_id, "status", {"status": "running", "step": step})
                    continue
                if mode == "custom":
                    if isinstance(data, dict) and data.get("echo"):
                        echo = str(data["echo"])
                    if isinstance(data, dict) and data.get("search"):
                        shown = " · ".join(str(q) for q in data["search"])
                        await state.emit(r, run_id, "status", {"status": "running", "step": f"🔍 {shown}"})
                        await state.emit(r, run_id, "tool", {"name": f"🔍 {shown}", "content": ""})
                    continue
                chunk, cmeta = data
                if isinstance(chunk, AIMessageChunk):
                    if chunk.usage_metadata:
                        usage["input"] += chunk.usage_metadata.get("input_tokens", 0)
                        usage["output"] += chunk.usage_metadata.get("output_tokens", 0)
                    if cmeta.get("langgraph_node") in answer_nodes and (piece := _text(chunk.content)):
                        if grounded and stream_id is not None and chunk.id != stream_id:
                            await state.emit(r, run_id, "reset", {"reason": "answer rewritten"})
                        if chunk.id != stream_id:
                            hold = NextStepFilter()
                            if echo:
                                await state.emit(r, run_id, "token", echo + "\n\n")
                        stream_id = chunk.id
                        streamed = True
                        if piece := hold.feed(piece) if grounded else piece:
                            await state.emit(r, run_id, "token", piece)
                elif isinstance(chunk, ToolMessage):
                    await state.emit(r, run_id, "tool", {"name": chunk.name, "content": _text(chunk.content)[:500]})
                    await db.audit("tool_call", chunk.name, {"content": _text(chunk.content)[:2000]}, run_id)
    except asyncio.CancelledError:  # arq abort / job timeout
        await state.emit(r, run_id, "cancelled", {"reason": "aborted"})
        await db.update_outcome(run_id, {"status": "cancelled"})
        raise
    except CloudBlocked as e:
        await state.emit(r, run_id, "error", {"message": str(e)})
        return {"status": "error"}
    except TRANSIENT as e:
        tries = ctx.get("job_try", 1)
        if not streamed and tries < 3:
            await state.emit(r, run_id, "status", {"status": "retrying", "attempt": tries + 1, "error": str(e)[:200]})
            raise Retry(defer=2 ** tries) from e
        return await _fail(r, run_id, job, decision, delivery, pol, e)
    except TimeoutError as e:
        if deadline is None or not deadline.expired():
            log.exception("run %s failed", run_id)
            return await _fail(r, run_id, job, decision, delivery, pol, e)
        too_late = True  # LINE reply window: stop and say so, in every mode (owner's choice 2026-11-09)
    except Exception as e:
        log.exception("run %s failed", run_id)
        return await _fail(r, run_id, job, decision, delivery, pol, e)

    cost = await _account(r, run_id, model, usage, pol)
    cost += float(escalate.get("cost") or 0)  # earlier tiers of a verify escalation: the run's total
    if cancelled:
        await state.emit(r, run_id, "cancelled", {"reason": "user"})
        await state.set_run_meta(r, run_id, status="cancelled")
        await db.update_outcome(run_id, {"status": "cancelled", "usage": usage}, cost)
        return {"status": "cancelled"}

    if too_late:
        text = str(ex.get("line_too_late_text") or "⌛ Too slow for the LINE reply window. Ask again or use the web.")
        await state.emit(r, run_id, "error", {"message": "LINE reply window missed"})
        await state.set_run_meta(r, run_id, status="error")
        await db.update_outcome(run_id, {"status": "too_late", "usage": usage, "model": model,
                                         "ms": int((time.monotonic() - started) * 1000)}, cost)
        await _deliver_line(job, decision, delivery, text, pol, text)
        return {"status": "too_late"}

    if gaming_stop:
        alt = _gaming_model(decision, ks)
        if streamed:
            await state.emit(r, run_id, "reset", {"reason": f"GPU GAMING: continuing on {alt}"})
        if alt == "defer":
            return await _defer(r, run_id, payload, queue, "GPU is GAMING: PRIVATE run paused")
        await state.emit(r, run_id, "status", {"status": "requeued", "reason": "GPU GAMING", "model": alt})
        await state.set_run_meta(r, run_id, status="queued")
        await _requeue(ctx, {**payload, "model": alt}, queue, 0)
        return {"status": "requeued"}

    elapsed = int((time.monotonic() - started) * 1000)
    snap = await graph.aget_state(cfg)
    vals = snap.values or {}

    if asked is not None or snap.interrupts:
        q = asked or dict(snap.interrupts[0].value or {})
        await state.emit(r, run_id, "interrupt", {**q, "run_id": run_id, "model": model, "usage": usage,
                                                  "cost_usd": cost, "ms": elapsed})
        await state.set_run_meta(r, run_id, status="awaiting_input")
        g_cfg = pol.get("grounding") or {}
        ttl = (int((coding_config().get("coding") or {}).get("approval_ttl_s", 259200)) if coding
               else int(g_cfg.get("pending_ttl_s", 86400)))
        await state.set_pending(r, job.thread_id, run_id=run_id, round_=int(q.get("round") or 1), ttl_s=ttl,
                                kind="coding" if coding else "grounded")
        await inbox.notify_question(
            run_id=run_id, thread_id=job.thread_id, channel=job.channel, q=q, round_=int(q.get("round") or 1),
            ttl_s=ttl, private=await state.is_thread_private(r, job.thread_id), coding=bool(coding),
            background=job.mode == "background", repo=(vals.get("coding") or {}).get("repo"))
        if not coding:
            await state.clarify_ctx_from_question(r, job.thread_id, str(q.get("question") or "")[:1000],
                                                  int((pol.get("clarify") or {}).get("context_ttl_s", 86400)))
        await db.update_outcome(run_id, {"status": "awaiting_input", "usage": usage, "ms": elapsed, "model": model,
                                         "clarify_round": q.get("round")}, cost)
        if job.channel == "line":
            await _deliver_line(job, decision, delivery,
                                _line_question(q, bool(_CJK.search(str(q.get("question") or "")))), pol)
        return {"status": "awaiting_input"}

    final = ""
    for m in reversed(vals.get("messages", [])):
        if isinstance(m, AIMessage):
            final = _text(m.content)
            break
    if not final.strip():
        final = _tool_fallback(vals.get("messages", []))
    if tier_note and final.strip() and not coding:
        final = f"{_tier_note(tier_note, payload.get('text') or final)}\n\n{final}"
    done: dict[str, Any] = {"text": final, "model": model, "usage": usage, "cost_usd": cost, "ms": elapsed}
    outcome: dict[str, Any] = {"status": "done", "usage": usage, "ms": elapsed, "model": model}
    if research:
        done["tier"] = outcome["tier"] = "research"
    if grounded and vals.get("answer"):
        ans, b = vals["answer"], vals.get("budget") or {}
        summary = {"verdict": ans.get("verdict"), "citations": ans.get("citations"),
                   "unverified": len(ans.get("unverified") or []), "budget": b}
        done["grounding"] = summary
        outcome["grounding"] = summary
        if ans.get("suggestions"):  # next steps (§12d): web buttons / LINE quick replies
            done["suggestions"] = outcome["suggestions"] = list(ans["suggestions"])
    checked = await _verify(r, run_id, payload, job, decision, route, model, ks, gpu, grounded, coding, required,
                            vals, final, escalate, meta)
    if checked.get("requeue"):
        if streamed:
            await state.emit(r, run_id, "reset", {"reason": f"verify failed: re-answering on {checked['requeue']}"})
        await state.emit(r, run_id, "status", {"status": "requeued", "reason": "verify failed",
                                               "model": checked["requeue"], "fails": checked["verify"]["fails"]})
        await state.emit(r, run_id, "decision", {**decision.model_dump(), "model": checked["requeue"]})
        await state.set_run_meta(r, run_id, status="queued")
        await db.update_outcome(run_id, {"status": "escalated", "usage": usage, "ms": elapsed, "model": model,
                                         "verify": checked["verify"]}, cost)
        await _requeue(ctx, {**payload, "model": checked["requeue"], "decision": decision.model_dump(),
                             "escalate": {**checked["escalate"], "cost": cost}}, queue, 0)
        return {"status": "requeued"}
    if checked.get("verify"):
        outcome["verify"] = done["verify"] = checked["verify"]
    answer = final  # what memory sees: without the verify warning
    if checked.get("warning"):
        final = done["text"] = f"{final}\n\n{checked['warning']}"
    if coding and vals.get("coding"):
        c = vals["coding"]
        summary = {k: c.get(k) for k in ("repo", "task_id", "status", "branch", "usage", "attempt", "revisions")}
        summary["tests_passed"] = (c.get("tests") or {}).get("passed")
        done["coding"] = summary
        outcome["coding"] = summary
    await state.emit(r, run_id, "done", done)
    await state.set_run_meta(r, run_id, status="done")
    await db.update_outcome(run_id, outcome, cost)
    if grounded or coding:
        await state.clear_clarify_ctx(r, job.thread_id)
    elif decision.route == "clarify" and final:
        await state.set_clarify_question(r, job.thread_id, final[:1000])
    if job.channel == "line":
        await _deliver_line(job, decision, delivery, final, pol, _private_line_notice(vals.get("messages", [])),
                            quick=done.get("suggestions"))
    if not coding and ctx.get("redis") is not None:
        try:
            await memory_jobs.after_turn(ctx["redis"], run_id=run_id, thread_id=job.thread_id,
                                         user_text=media.strip_blocks(payload.get("text") or ""), answer=answer,
                                         private=decision.private, channel=job.channel)
        except Exception:
            log.exception("memory after_turn failed")
        try:
            await history.after_turn(ctx["redis"], thread_id=job.thread_id, messages=vals.get("messages", []),
                                     task_type=decision.task_type, private=decision.private)
        except Exception:
            log.exception("history after_turn failed")
    return {"status": "done"}


async def _verify(r, run_id: str, payload: dict[str, Any], job: Job, decision: Decision, route: str, model: str,
                  ks: str, gpu: str, grounded: bool, coding: bool, required: str | None, vals: dict[str, Any],
                  final: str, escalate: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """L9 (§12): check the answer; re-run a failed one on the next tier, or deliver it with a warning + Inbox item."""
    if coding:
        return {}
    c = verify.cfg()
    messages = vals.get("messages", [])
    body = (vals.get("answer_body") or _strip_echo(final, vals)) if grounded else final
    if decision.tier == "research":   # every claim was already checked against primary sources (§12d)
        return {}
    if not verify.should_check(route=route, task_type=decision.task_type, body=body, c=c):
        return {}
    request = (vals.get("question") if grounded else None) or payload.get("text") or ""
    t0 = time.monotonic()
    res = await verify.check(request=request, answer=body, body=body, messages=messages, private=decision.private,
                             gpu=gpu, killswitch=ks, grounding=vals.get("answer") if grounded else None,
                             required_tool=required)
    history = list(escalate.get("history") or []) + [
        {"model": model, "passed": res.passed, "fails": res.fails, "score": res.score, "checker": res.checker}]
    out = {**res.dump(), "ms": int((time.monotonic() - t0) * 1000), "escalations": len(history) - 1,
           "history": history}
    if res.passed:
        return {"verify": out}
    nxt = verify.next_model(model, private=decision.private, killswitch=ks)
    blocked = ("max escalations" if len(history) - 1 >= int(c.get("max_escalations", 2)) else
               "LINE reply window" if job.channel == "line" else
               "no higher tier" if nxt is None else
               "turn wrote data" if verify.wrote_something(messages) else
               "no start checkpoint" if not meta.get("verify_start") else None)
    if blocked is None:
        decision.reasons.append(f"verify: {'; '.join(res.fails)} → re-answer on {nxt}")
        return {"verify": out, "requeue": nxt, "escalate": {"history": history}}
    out["stopped"] = blocked
    log.info("run %s failed verify (%s), not escalated: %s", run_id, res.fails, blocked)
    if c.get("inbox", True):
        tried = " → ".join(h["model"] for h in history)
        await inbox.add("verify", f"Answer failed verification: {request[:60]}",
                        f"Checks: {'; '.join(res.fails)}\nModels: {tried}\nNot re-run: {blocked}\n\n"
                        f"Request:\n{request[:1000]}\n\nAnswer:\n{body[:2000]}",
                        priority="normal", private=decision.private, run_id=run_id, thread_id=job.thread_id,
                        detail={"verify": out})
    zh = bool(_CJK.search(request))
    return {"verify": out, "warning": c.get("warning_zh" if zh else "warning_en")}


async def _fail(r, run_id, job, decision, delivery, pol, e: Exception) -> dict[str, Any]:
    msg = f"{type(e).__name__}: {e}"[:500]
    await state.emit(r, run_id, "error", {"message": msg})
    await state.set_run_meta(r, run_id, status="error")
    await db.update_outcome(run_id, {"status": "error", "error": msg})
    if job.channel == "line":
        await _deliver_line(job, decision, delivery, "Sorry, that failed. Check the web app for details.", pol)
    return {"status": "error"}


async def _account(r, run_id: str, model: str, usage: dict[str, int], pol: dict[str, Any]) -> float:
    price = (pol.get("prices_usd_per_mtok") or {}).get(model, {"input": 0, "output": 0})
    cost = (usage["input"] * price.get("input", 0) + usage["output"] * price.get("output", 0)) / 1e6
    provider = (pol.get("providers") or {}).get(model, "local")
    if usage["input"] or usage["output"]:
        await db.log_usage(run_id, provider, model, usage["input"], usage["output"], cost)
    if cost > 0:
        await state.add_spend(r, provider, cost)
        for key, msg in await check_budget(pol):
            await send_alert(key, msg)
    return cost

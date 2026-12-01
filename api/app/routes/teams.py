"""Microsoft Teams messaging endpoint (§4b): Bot Framework JWT check, then the group bot (app/teams_group.py).
Teams expects an answer within 15 s, so the work runs after the 200."""
import json
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from .. import teams_group
from ..channels import teams

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/teams/messages")
async def messages(request: Request, background: BackgroundTasks,
                   authorization: str | None = Header(default=None)):
    if not teams.configured():
        raise HTTPException(503, "Teams bot not configured")
    try:
        activity = json.loads(await request.body() or b"{}")
    except ValueError:
        raise HTTPException(400, "bad json")
    if not isinstance(activity, dict) or not await teams.verify(authorization, activity):
        raise HTTPException(401, "bad token")
    background.add_task(_safe_handle, activity, request.app.state.arq)
    return {}


async def _safe_handle(activity: dict[str, Any], arq: Any = None) -> None:
    try:
        await teams_group.handle(activity, arq)
    except Exception:
        log.exception("Teams activity handling failed")

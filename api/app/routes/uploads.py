"""Uploads (§4, §5 phase 9): POST the raw file body; the media-worker starts extracting right away."""
import asyncio
import logging
from urllib.parse import quote, unquote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response

from .. import media, state
from ..auth import require_owner
from .web import _thread_id

router = APIRouter(prefix="/api/agent")
log = logging.getLogger(__name__)
_INLINE_DOCS = ("application/pdf", "text/plain")


@router.post("/uploads")
async def upload(request: Request, thread: str | None = None, owner: str = Depends(require_owner)):
    """Body = the file (any Content-Type; the real type is sniffed). Optional `X-Filename` (URI-encoded) and
    `?thread=<id>`; a file for a PRIVATE chat is extracted locally only."""
    thread_id = _thread_id(thread) if thread else None
    private = bool(thread_id) and await state.is_thread_private(state.get_redis(), thread_id)
    if (n := request.headers.get("content-length")) and n.isdigit() and int(n) > media.max_bytes("web"):
        raise HTTPException(413, f"file too large (limit {media.max_bytes('web') // (1024 * 1024)} MB)")
    try:
        att = await media.store(request.stream(), channel="web", thread_id=thread_id,
                                filename=unquote(request.headers.get("x-filename") or ""), private=private)
    except media.MediaError as e:
        raise HTTPException(415 if "type" in str(e) else 413 if "large" in str(e) else 400, str(e))
    await request.app.state.arq.enqueue_job("extract_attachment", att["id"], _job_id=f"extract:{att['id']}",
                                            _queue_name=media.media_queue())
    return media.public(att)


@router.get("/uploads/{att_id}")
async def get_upload(att_id: str, owner: str = Depends(require_owner)):
    rows = await media.get([att_id])
    if not rows:
        raise HTTPException(404, "unknown attachment")
    return media.public(rows[0])


@router.get("/uploads/{att_id}/file")
async def get_upload_file(att_id: str, owner: str = Depends(require_owner)):
    """The file itself, for the chat to preview (`<img>`/`<audio>`/`<video>` pass the JWT as `?token=`). Pictures come
    back as a downscaled JPEG without EXIF/GPS; audio/video support Range (seeking); Office files download."""
    rows = await media.get([att_id])
    path = media.file_path(rows[0]["sha256"]) if rows else None
    if not rows or not path.exists():
        raise HTTPException(404, "unknown attachment")
    att = rows[0]
    mime = att["mime"]
    inline = att["kind"] in ("image", "voice", "video") or mime in _INLINE_DOCS
    headers = {"Cache-Control": "private, max-age=86400", "X-Content-Type-Options": "nosniff",
               "Content-Disposition": f"{'inline' if inline else 'attachment'}; "
                                      f"filename*=UTF-8''{quote(att['filename'] or att['id'])}"}
    if mime != "application/pdf":   # Chrome will not render a PDF in a sandboxed document
        headers["Content-Security-Policy"] = "default-src 'none'; img-src 'self'; media-src 'self'; sandbox"
    if att["kind"] == "image":
        side = int((media.cfg().get("image") or {}).get("preview_max_side", 2048))
        try:
            return Response(await asyncio.to_thread(media.jpeg_bytes, path, side), media_type="image/jpeg",
                            headers=headers)
        except Exception as e:
            log.warning("no preview for %s: %s", att_id, e)
    if mime == "text/plain":
        mime = "text/plain; charset=utf-8"
    return FileResponse(path, media_type=mime, headers=headers)

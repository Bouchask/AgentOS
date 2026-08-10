"""Chat route delegating requests to the injected Orchestrator."""
from __future__ import annotations
import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from agents.orchestrator import AgentRequest
from schemas.chat import ChatRequest
from backend.dependencies import get_dependencies

_PDF_REQUEST = re.compile(r"\b(?:pdf|latex|report|rapport|resume|cv)\b", re.IGNORECASE)


def _scoped_session(request: Request, session_id: str) -> str:
    """Namespace a session by tenant before it reaches persistent memory."""
    tenant = getattr(getattr(request, "state", None), "tenant", None)
    return f"{tenant.tenant_id}:{session_id}" if tenant is not None else session_id


def _upload_root() -> Path:
    """Return the same sandbox root used by the discovered filesystem tools."""
    return Path(os.getenv("MCP_FILESYSTEM_ROOT", Path.cwd())).resolve()


async def _save_pdf_upload(upload: UploadFile, *, root: Path, max_bytes: int) -> tuple[Path, str]:
    """Validate and temporarily persist one PDF for the MCP PDF tool.

    The random basename prevents user-controlled path traversal. The caller
    owns cleanup and must remove the returned file after extraction.
    """
    original_name = Path(upload.filename or "resume.pdf").name
    if Path(original_name).suffix.lower() != ".pdf":
        raise ValueError("Only PDF uploads are supported")
    if upload.content_type not in {None, "application/pdf", "application/octet-stream"}:
        raise ValueError("Upload must have PDF content type")
    content = await upload.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise ValueError("PDF upload exceeds the configured size limit")
    if not content.startswith(b"%PDF-"):
        raise ValueError("Uploaded file is not a valid PDF")
    upload_dir = root / ".mcp_uploads"
    await asyncio.to_thread(upload_dir.mkdir, parents=True, exist_ok=True)
    path = upload_dir / f"{uuid.uuid4().hex}.pdf"
    await asyncio.to_thread(path.write_bytes, content)
    return path, original_name


def _orchestrator_response(result: Any, request: Request, *, attachment: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize an Orchestrator response for JSON chat clients."""
    metadata = {"request_id": result.metadata.get("request_id", request.headers.get("X-Request-ID")), "latency_ms": result.latency * 1000, **result.metadata}
    if attachment is not None:
        metadata["attachment"] = attachment
    tool_output = metadata.get("tool_output")
    if result.tool_used == "latex" and isinstance(tool_output, dict) and isinstance(tool_output.get("filename"), str):
        filename = tool_output["filename"]
        metadata["pdf"] = {"preview_url": f"/tools/latex/artifacts/{filename}", "download_url": f"/tools/latex/artifacts/{filename}?download=true"}
    return {"success": result.success, "data": {"message": result.message, "model": result.model, "tool_used": result.tool_used, "pdf": metadata.get("pdf"), "attachment": attachment}, "error": None if result.success else {"code": "orchestration_failed", "message": result.error}, "metadata": metadata}

def create_chat_router():
    """Return the ``/chat`` API router; all work remains in the Orchestrator."""
    router = APIRouter(prefix="/chat", tags=["chat"])

    @router.post("/stream")
    async def chat_stream(payload: ChatRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> Any:
        """Emit lifecycle progress and the final response as server-sent events."""
        from fastapi.responses import StreamingResponse

        async def events():
            yield f"event: progress\ndata: {json.dumps({'stage': 'accepted'})}\n\n"
            result = await chat(payload, request, dependencies)
            yield f"event: complete\ndata: {json.dumps(result, default=str)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @router.post("/upload")
    async def chat_upload(
        request: Request,
        file: UploadFile = File(...),
        message: str = Form("Analyze the uploaded resume and summarize the candidate's experience, skills, and education.", min_length=1, max_length=100_000),
        user_id: str = Form("dashboard-user", min_length=1, max_length=256),
        session_id: str = Form(..., min_length=1, max_length=256),
        dependencies: Any = Depends(get_dependencies),
    ) -> dict[str, Any]:
        """Extract an uploaded PDF through MCP, then run normal orchestration."""
        uploaded_path: Path | None = None
        original_name = Path(file.filename or "resume.pdf").name
        attachment: dict[str, Any] = {"filename": original_name, "media_type": "application/pdf"}
        try:
            root = _upload_root()
            uploaded_path, original_name = await _save_pdf_upload(file, root=root, max_bytes=dependencies.settings.max_upload_size)
            attachment["filename"] = original_name
            pdf_result = await dependencies.mcp_client.execute_tool("pdf", {"path": str(uploaded_path.relative_to(root))})
            if not pdf_result.success or not isinstance(pdf_result.output, dict):
                return {"success": False, "data": None, "error": {"code": "pdf_extraction_failed", "message": pdf_result.error or "Unable to extract PDF text."}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": pdf_result.latency_ms}}
            extracted_text = pdf_result.output.get("text", "")
            if not isinstance(extracted_text, str) or not extracted_text.strip():
                return {"success": False, "data": None, "error": {"code": "pdf_has_no_text", "message": "The PDF contains no extractable text. OCR is not enabled."}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": pdf_result.latency_ms}}
            attachment["characters"] = len(extracted_text)
            enriched_message = f"{message.strip()}\n\n[Uploaded PDF: {original_name}]\n{extracted_text}"
            scoped_session = _scoped_session(request, session_id)
            store = getattr(dependencies, "attachment_store", None)
            if store is not None:
                await store.save_pdf(scoped_session, uploaded_path, original_name)
            payload = ChatRequest(message=enriched_message, user_id=user_id, session_id=session_id, metadata={"client": "dashboard", "attachment": attachment})
            request_data = payload.model_dump()
            request_data["session_id"] = scoped_session
            result = await dependencies.orchestrator.process(AgentRequest(**request_data))
            return _orchestrator_response(result, request, attachment=attachment)
        except (OSError, ValueError) as exc:
            return {"success": False, "data": None, "error": {"code": "invalid_pdf_upload", "message": str(exc)}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": 0}}
        finally:
            await file.close()
            if uploaded_path is not None:
                await asyncio.to_thread(uploaded_path.unlink, missing_ok=True)

    @router.post("")
    async def chat(payload: ChatRequest, request: Request, dependencies: Any = Depends(get_dependencies)) -> dict[str, Any]:
        """Process one validated conversation turn and normalize its API envelope."""
        if dependencies.report_service is not None and _PDF_REQUEST.search(payload.message):
            try:
                scoped_session = _scoped_session(request, payload.session_id)
                history = await dependencies.memory.get_history(scoped_session)
                context = "\n".join(f"{item.get('role', 'user')}: {item.get('content', '')}" for item in history)
                artifact = await dependencies.report_service.generate(payload.message, context=context)
                filename = artifact["filename"]
                pdf = {"preview_url": f"/tools/latex/artifacts/{filename}", "download_url": f"/tools/latex/artifacts/{filename}?download=true"}
                # PDF requests bypass the normal Orchestrator path, so persist
                # their completed turn explicitly to keep session history
                # consistent with ordinary chat requests.
                try:
                    await dependencies.memory.append_turn(
                        scoped_session,
                        user_message=payload.message,
                        assistant_message="Your report has been generated as a PDF.",
                    )
                except Exception as memory_error:  # noqa: BLE001
                    logger = getattr(dependencies, "logger", None)
                    if logger is not None:
                        logger.warning("chat_pdf_memory_persist_failed: %s", memory_error)
                return {"success": True, "data": {"message": "Your report has been generated as a PDF.", "model": artifact["model"], "tool_used": "latex", "pdf": pdf}, "error": None, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": artifact.get("compile_latency_ms", 0), "pdf": pdf}}
            except Exception as exc:
                return {"success": False, "data": None, "error": {"code": "pdf_generation_failed", "message": str(exc)}, "metadata": {"request_id": request.headers.get("X-Request-ID"), "latency_ms": 0}}
        request_data = payload.model_dump()
        request_data["session_id"] = _scoped_session(request, payload.session_id)
        result = await dependencies.orchestrator.process(AgentRequest(**request_data))
        metadata = {"request_id": result.metadata.get("request_id", request.headers.get("X-Request-ID")), "latency_ms": result.latency * 1000, **result.metadata}
        tool_output = metadata.get("tool_output")
        if result.tool_used == "latex" and isinstance(tool_output, dict) and isinstance(tool_output.get("filename"), str):
            filename = tool_output["filename"]
            metadata["pdf"] = {"preview_url": f"/tools/latex/artifacts/{filename}", "download_url": f"/tools/latex/artifacts/{filename}?download=true"}
        return {"success": result.success, "data": {"message": result.message, "model": result.model, "tool_used": result.tool_used, "pdf": metadata.get("pdf")}, "error": None if result.success else {"code": "orchestration_failed", "message": result.error}, "metadata": metadata}
    return router

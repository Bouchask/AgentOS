"""Transport-level middleware for observability and baseline HTTP security."""
from __future__ import annotations
import time, uuid
from typing import Any

def register_middleware(app: Any, settings: Any) -> None:
    """Register middleware once on a newly-created FastAPI application."""
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.trusted_hosts))
    @app.middleware("http")
    async def observability_and_security(request: Any, call_next: Any) -> Any:
        """Enforce body bounds and attach request/latency identifiers to every response."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        from backend.security import authenticate
        if settings.require_api_key and request.url.path not in {"/health", "/docs", "/openapi.json", "/redoc"} and authenticate(request, settings) is None:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=401, content={"success": False, "data": None, "error": {"code": "unauthorized", "message": "Valid API credentials are required."}, "metadata": {"request_id": request_id, "latency_ms": 0}})
        tenant = authenticate(request, settings)
        if tenant is not None:
            request.state.tenant = tenant
        content_length = request.headers.get("content-length")
        # Multipart boundaries and form fields add a small envelope around the
        # binary file; the route enforces the exact file-size limit itself.
        max_body_size = settings.max_upload_size + 256_000 if request.url.path == "/chat/upload" else settings.max_request_size
        if content_length is not None and int(content_length) > max_body_size:
            from fastapi.responses import JSONResponse
            return JSONResponse(status_code=413, content={"success": False, "data": None, "error": {"code": "request_too_large", "message": "Request body exceeds configured size."}, "metadata": {"request_id": request_id, "latency_ms": 0}})
        start = time.monotonic()
        try: response = await call_next(request)
        except Exception: raise
        latency_ms = (time.monotonic() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        observability = getattr(request.app.state, "observability", None)
        if observability is not None:
            await observability.observe(request.method, request.url.path, response.status_code, latency_ms)
        return response

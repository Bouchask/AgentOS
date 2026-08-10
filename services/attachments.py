"""Private, session-scoped storage for files that may be used by an agent tool."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import shutil
from pathlib import Path
from typing import Any


class SessionAttachmentStore:
    """Retain the latest uploaded PDF for a session so a later mail turn can attach it."""

    def __init__(self, root: str | Path = "data/session_attachments") -> None:
        self._root = Path(root).resolve()

    def _session_dir(self, session_id: str) -> Path:
        digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        return self._root / digest

    async def save_pdf(self, session_id: str, source: Path, filename: str) -> None:
        """Copy one validated PDF to private session storage."""
        destination = self._session_dir(session_id) / "resume.pdf"
        await asyncio.to_thread(destination.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.copyfile, source, destination)
        await asyncio.to_thread((destination.with_suffix(".name")).write_text, filename, "utf-8")

    async def latest_pdf(self, session_id: str) -> dict[str, Any] | None:
        """Return the retained PDF in Gmail's attachment format, if it exists."""
        directory = self._session_dir(session_id)
        path = directory / "resume.pdf"
        if not await asyncio.to_thread(path.is_file):
            return None
        content = await asyncio.to_thread(path.read_bytes)
        filename_path = path.with_suffix(".name")
        filename = await asyncio.to_thread(filename_path.read_text, "utf-8") if await asyncio.to_thread(filename_path.is_file) else "resume.pdf"
        return {"filename": Path(filename).name or "resume.pdf", "mime_type": "application/pdf", "content_base64": base64.b64encode(content).decode("ascii")}

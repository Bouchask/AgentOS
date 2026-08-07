"""Sandboxed PDF text extraction with optional pypdf/Poppler backends."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Protocol, Sequence

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class PdfExtractor(Protocol):
    """Strategy contract for PDF extraction implementations."""

    @property
    def name(self) -> str:
        """Return the extractor identifier."""

    @property
    def available(self) -> bool:
        """Return whether the extractor can run in this environment."""

    async def extract(self, path: Path, *, max_pages: int) -> str:
        """Extract text from a validated PDF path."""


class PypdfExtractor:
    """Open-source pure-Python extractor using the optional ``pypdf`` package."""

    @property
    def name(self) -> str:
        """Identify the pypdf implementation."""
        return "pypdf"

    @property
    def available(self) -> bool:
        """Check import availability without failing module discovery."""
        try:
            import pypdf  # noqa: F401
        except ImportError:
            return False
        return True

    async def extract(self, path: Path, *, max_pages: int) -> str:
        """Read page text off the event loop because pypdf is synchronous."""
        return await asyncio.to_thread(self._extract_sync, path, max_pages)

    @staticmethod
    def _extract_sync(path: Path, max_pages: int) -> str:
        """Extract text from at most the configured number of pages."""
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages[:max_pages]).strip()


class PopplerExtractor:
    """Extractor strategy backed by the open-source Poppler ``pdftotext`` CLI."""

    def __init__(self, executable: str = "pdftotext", *, timeout_seconds: float = 20.0) -> None:
        """Configure a fixed executable and bounded subprocess timeout."""
        if timeout_seconds <= 0:
            raise ValueError("PDF extractor timeout must be positive")
        self._executable = executable
        self._timeout_seconds = timeout_seconds

    @property
    def name(self) -> str:
        """Identify the Poppler implementation."""
        return "poppler"

    @property
    def available(self) -> bool:
        """Check that the configured executable is installed."""
        return shutil.which(self._executable) is not None

    async def extract(self, path: Path, *, max_pages: int) -> str:
        """Extract text using a fixed command and no shell interpretation."""
        process = await asyncio.create_subprocess_exec(
            self._executable,
            "-f",
            "1",
            "-l",
            str(max_pages),
            "-layout",
            str(path),
            "-",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=self._timeout_seconds)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
            raise
        if process.returncode != 0:
            raise RuntimeError(stderr.decode("utf-8", errors="replace")[-1_000:].strip() or "pdftotext failed")
        return stdout.decode("utf-8", errors="replace").strip()


class CompositePdfExtractor:
    """Try installed open-source strategies in priority order."""

    def __init__(self, extractors: Sequence[PdfExtractor]) -> None:
        """Inject extraction strategies to keep the server fully testable."""
        self._extractors = tuple(extractors)

    @property
    def name(self) -> str:
        """Describe the selected strategy set in health and result metadata."""
        return "+".join(extractor.name for extractor in self._extractors if extractor.available) or "unavailable"

    @property
    def available(self) -> bool:
        """Return whether at least one strategy is installed."""
        return any(extractor.available for extractor in self._extractors)

    async def extract(self, path: Path, *, max_pages: int) -> str:
        """Try each available extractor and preserve the last useful error."""
        last_error: Exception | None = None
        for extractor in self._extractors:
            if not extractor.available:
                continue
            try:
                return await extractor.extract(path, max_pages=max_pages)
            except Exception as exc:  # Try the next compatible backend.
                last_error = exc
        raise RuntimeError(str(last_error or "No PDF extractor is installed"))


class PdfToolServer:
    """Read PDF text only from a configured filesystem sandbox."""

    def __init__(self, root: Path | None = None, *, extractor: PdfExtractor | None = None, max_bytes: int = 10_000_000, max_pages: int = 50, max_output_characters: int = 200_000) -> None:
        """Configure path confinement, resource limits, and extraction strategy."""
        if max_bytes < 1 or max_pages < 1 or max_output_characters < 1:
            raise ValueError("PDF limits must be positive")
        self._root = (root or Path.cwd()).resolve()
        self._extractor = extractor or CompositePdfExtractor((PypdfExtractor(), PopplerExtractor()))
        self._max_bytes = max_bytes
        self._max_pages = max_pages
        self._max_output_characters = max_output_characters

    @property
    def info(self) -> ToolInfo:
        """Expose the safe read-only PDF capability and backend metadata."""
        return ToolInfo(
            name="pdf",
            description="Extract text from a PDF inside the configured filesystem sandbox.",
            input_schema={"type": "object", "required": ["path"], "properties": {"path": {"type": "string", "minLength": 1}, "max_pages": {"type": "integer", "minimum": 1, "maximum": self._max_pages}}},
            server_name="pdf",
            metadata={"read_only": True, "root": str(self._root), "extractor": self._extractor.name},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Validate a sandboxed PDF path and return bounded extracted text."""
        raw_path = request.arguments.get("path")
        max_pages = request.arguments.get("max_pages", self._max_pages)
        try:
            path = self._resolve(raw_path)
            if not isinstance(max_pages, int) or isinstance(max_pages, bool) or not 1 <= max_pages <= self._max_pages:
                raise ValueError(f"max_pages must be an integer from 1 to {self._max_pages}")
            if path.suffix.lower() != ".pdf":
                raise ValueError("path must point to a .pdf file")
            if not path.is_file():
                raise ValueError("PDF file does not exist")
            if path.stat().st_size > self._max_bytes:
                raise ValueError("PDF exceeds configured size limit")
            text = await self._extractor.extract(path, max_pages=max_pages)
            truncated = len(text) > self._max_output_characters
            return ToolResult(success=True, tool_name="pdf", output={"path": str(path.relative_to(self._root)), "text": text[: self._max_output_characters], "characters": len(text), "truncated": truncated}, metadata={"extractor": self._extractor.name})
        except (OSError, RuntimeError, ValueError, asyncio.TimeoutError) as exc:
            return ToolResult(success=False, tool_name="pdf", error=str(exc), metadata={"extractor": self._extractor.name})

    async def health_check(self) -> ToolHealth:
        """Report sandbox and extractor availability without reading a PDF."""
        available = self._root.is_dir() and self._extractor.available
        return ToolHealth(name="pdf", status=HealthStatus.HEALTHY if available else HealthStatus.DEGRADED, message=None if available else "Install pypdf or Poppler (pdftotext) to enable PDF extraction.", metadata={"root": str(self._root), "extractor": self._extractor.name})

    def _resolve(self, value: object) -> Path:
        """Resolve a relative PDF path and reject traversal or absolute paths."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError("path must be a non-empty relative string")
        candidate = Path(value)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise ValueError("path escapes the configured filesystem sandbox")
        return resolved


def create_server() -> PdfToolServer:
    """Create a sandbox rooted at the application directory."""
    root = Path(os.getenv("MCP_FILESYSTEM_ROOT", Path.cwd()))
    return PdfToolServer(root=root)

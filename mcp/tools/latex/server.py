"""Safe local LaTeX compiler that returns a persisted PDF artifact path."""

from __future__ import annotations

import asyncio
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ...models import HealthStatus, ToolHealth, ToolInfo, ToolRequest, ToolResult


class LatexToolServer:
    """Compile bounded LaTeX source with shell escape disabled.

    The compiler runs inside a temporary directory and only the resulting PDF
    is copied into the injected output directory.  This prevents auxiliary
    files from polluting the repository and avoids allowing arbitrary command
    execution through LaTeX's shell-escape feature.
    """

    def __init__(
        self,
        output_dir: Path | None = None,
        *,
        executable: str = "pdflatex",
        timeout_seconds: float = 30.0,
        max_source_characters: int = 250_000,
        artifact_ttl_seconds: int = 86_400,
    ) -> None:
        """Configure the compiler executable, output sandbox, and resource limits."""
        if timeout_seconds <= 0 or max_source_characters < 1 or artifact_ttl_seconds < 60:
            raise ValueError("LaTeX limits must be positive")
        self._output_dir = (output_dir or Path.cwd() / "generated_pdfs").resolve()
        self._executable = executable
        self._timeout_seconds = timeout_seconds
        self._max_source_characters = max_source_characters
        self._artifact_ttl = timedelta(seconds=artifact_ttl_seconds)

    @property
    def info(self) -> ToolInfo:
        """Expose the compile operation and its safe input contract."""
        return ToolInfo(
            name="latex",
            description="Compile validated LaTeX content into a local PDF artifact using a high-quality modern template. Provide only the body content.",
            input_schema={
                "type": "object",
                "required": ["content"],
                "properties": {
                    "title": {"type": "string", "maxLength": 200},
                    "author": {"type": "string", "maxLength": 100},
                    "content": {"type": "string", "minLength": 1},
                    "filename": {"type": "string", "pattern": r"^[a-zA-Z0-9_-]{1,80}$"},
                },
            },
            server_name="latex",
            metadata={"compiler": self._executable, "shell_escape": False, "output_format": "pdf", "output_dir": str(self._output_dir)},
        )

    async def execute(self, request: ToolRequest) -> ToolResult:
        """Compile one source document and return its PDF path and metadata."""
        content = request.arguments.get("content")
        title = request.arguments.get("title", "Generated Report")
        author = request.arguments.get("author", "AI Assistant")
        filename = request.arguments.get("filename", "document")
        try:
            safe_name = self._validate_filename(filename)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("'content' must be a non-empty string")
            if len(content) > self._max_source_characters:
                raise ValueError("LaTeX content exceeds the configured size limit")
            if shutil.which(self._executable) is None:
                raise RuntimeError(f"LaTeX compiler '{self._executable}' is not installed")
            
            source = f"""\\documentclass[11pt,a4paper]{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{xcolor}}
\\usepackage{{mathpazo}} % Palatino font
\\usepackage{{helvet}} % Helvetica for sans-serif
\\usepackage[T1]{{fontenc}}
\\usepackage{{titlesec}}
\\usepackage{{fancyhdr}}
\\usepackage[colorlinks=true,linkcolor=blue!70!black,urlcolor=blue!70!black]{{hyperref}}
\\usepackage{{tcolorbox}}

\\definecolor{{brandblue}}{{rgb}}{{0.0, 0.2, 0.4}}
\\titleformat{{\\section}}{{\\color{{brandblue}}\\normalfont\\Large\\sffamily\\bfseries}}{{\\thesection}}{{1em}}{{}}
\\titleformat{{\\subsection}}{{\\color{{brandblue!80}}\\normalfont\\large\\sffamily\\bfseries}}{{\\thesubsection}}{{1em}}{{}}

\\pagestyle{{fancy}}
\\fancyhf{{}}
\\rhead{{\\sffamily\\small {author}}}
\\lhead{{\\sffamily\\small {title}}}
\\cfoot{{\\sffamily\\thepage}}

\\title{{\\vspace{{-1.5cm}}\\color{{brandblue}}\\sffamily\\bfseries\\Huge {title}}}
\\author{{\\sffamily\\Large {author}}}
\\date{{\\sffamily\\today}}

\\begin{{document}}
\\maketitle
\\thispagestyle{{fancy}}

{content}

\\end{{document}}"""
            self._output_dir.mkdir(parents=True, exist_ok=True)
            self._cleanup_expired()
            started = time.monotonic()
            compiled_pdf = await self._compile(source, safe_name)
            destination = self._output_dir / f"{safe_name}.pdf"
            destination.write_bytes(compiled_pdf)
            return ToolResult(
                success=True,
                tool_name="latex",
                output={
                    "pdf_path": str(destination),
                    "filename": destination.name,
                    "size_bytes": destination.stat().st_size,
                    "compile_latency_ms": (time.monotonic() - started) * 1_000,
                },
            )
        except (OSError, RuntimeError, ValueError, asyncio.TimeoutError) as exc:
            return ToolResult(success=False, tool_name="latex", error=str(exc))

    async def health_check(self) -> ToolHealth:
        """Report compiler availability and whether the output sandbox is usable."""
        compiler_available = shutil.which(self._executable) is not None
        output_ready = self._output_dir.exists() or self._output_dir.parent.is_dir()
        status = HealthStatus.HEALTHY if compiler_available and output_ready else HealthStatus.UNHEALTHY
        return ToolHealth(
            name="latex",
            status=status,
            message=None if status is HealthStatus.HEALTHY else "LaTeX compiler or output directory is unavailable.",
            metadata={"compiler": self._executable, "output_dir": str(self._output_dir)},
        )

    def _cleanup_expired(self) -> None:
        """Delete only expired PDF artifacts created in this output directory."""
        cutoff = datetime.now(timezone.utc) - self._artifact_ttl
        for artifact in self._output_dir.glob("*.pdf"):
            modified = datetime.fromtimestamp(artifact.stat().st_mtime, timezone.utc)
            if modified < cutoff:
                artifact.unlink(missing_ok=True)

    async def _compile(self, source: str, filename: str) -> bytes:
        """Compile in isolation, retrying once without a broken generated TOC."""
        try:
            return await self._compile_once(source, filename)
        except RuntimeError as first_error:
            # Local LLMs occasionally emit an invalid counter/TOC entry.  The
            # report remains useful without a contents page, and retrying with
            # the command removed avoids returning an opaque TeX failure.
            if r"\tableofcontents" not in source:
                raise
            fallback_source = re.sub(r"^[ \t]*\\tableofcontents\s*$", "", source, flags=re.MULTILINE)
            # Also discard non-numeric counter directives commonly emitted by
            # models (for example ``\\setcounter{tocdepth}{\\value{section}}``).
            fallback_source = re.sub(
                r"\\setcounter\{(?:tocdepth|secnumdepth)\}\{[^}]*\}",
                "",
                fallback_source,
            )
            if fallback_source == source:
                raise
            try:
                return await self._compile_once(fallback_source, filename)
            except RuntimeError:
                raise first_error

    async def _compile_once(self, source: str, filename: str) -> bytes:
        """Run one isolated pdflatex attempt and return PDF bytes."""
        import tempfile

        with tempfile.TemporaryDirectory(prefix="mcp-latex-") as directory:
            workdir = Path(directory)
            tex_path = workdir / f"{filename}.tex"
            tex_path.write_text(source, encoding="utf-8")
            process = await asyncio.create_subprocess_exec(
                self._executable,
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-no-shell-escape",
                tex_path.name,
                cwd=workdir,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            try:
                output, _ = await asyncio.wait_for(process.communicate(), timeout=self._timeout_seconds)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise
            pdf_path = workdir / f"{filename}.pdf"
            if process.returncode != 0 or not pdf_path.is_file():
                details = output.decode("utf-8", errors="replace")[-2_000:]
                raise RuntimeError(f"LaTeX compilation failed: {details.strip()}")
            # Read bytes before the context manager removes the temporary tree.
            return pdf_path.read_bytes()

    @staticmethod
    def _validate_filename(value: object) -> str:
        """Accept a safe basename only; paths and extensions are rejected."""
        if not isinstance(value, str) or re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value) is None:
            raise ValueError("filename must contain only letters, numbers, '_' or '-'")
        return value


def create_server() -> LatexToolServer:
    """Factory used by recursive MCP tool discovery."""
    return LatexToolServer()

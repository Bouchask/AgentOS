"""Uvicorn entry point for the production API server."""
from __future__ import annotations
from config.settings import APISettings
from .app import create_app

app = create_app(APISettings())

def run() -> None:
    """Run Uvicorn only when explicitly invoked, never on module import."""
    import uvicorn
    settings = app.state.settings
    uvicorn.run("backend.main:app", host=settings.host, port=settings.port, log_level=settings.log_level.lower(), reload=settings.debug)

if __name__ == "__main__": run()

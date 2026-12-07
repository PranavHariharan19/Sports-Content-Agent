"""Vercel Serverless ASGI entrypoint for Sports Content Studio."""
import os
from pathlib import Path
import sys
import traceback

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Guarantee serverless writable /tmp paths before importing app.main
os.environ.setdefault("VERCEL", "1")

try:
    from app.main import app  # noqa: E402, F401
except Exception as startup_exc:  # pragma: no cover - surfaced only on serverless cold-start failure
    tb = traceback.format_exc()
    print(f"[VERCEL STARTUP ERROR] {startup_exc!r}\n{tb}", file=sys.stderr, flush=True)
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI(title="Sports Content Studio (Startup Diagnostic)")

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def _startup_error(full_path: str = ""):
        return JSONResponse(
            status_code=500,
            content={
                "status": "startup_error",
                "error_type": type(startup_exc).__name__,
                "error": str(startup_exc),
                "traceback": tb.splitlines()[-15:],
            },
        )

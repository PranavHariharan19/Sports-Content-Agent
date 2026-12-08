from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import sys
from typing import AsyncGenerator, Dict, List, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.discovery import router as discovery_router
from app.api.facts import router as facts_router
from app.api.media import router as media_router
from app.api.publish import router as publish_router
from app.api.render import router as render_router
from app.api.script import router as script_router
from app.api.sources import router as sources_router
from app.api.voice import router as voice_router
from app.logging_config import get_logger, setup_logging
from pipeline.db import DatabaseManager
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus, SportType, StageName
from schemas.config import RootConfig, load_config
from schemas.job import JobRecord, StageRunRecord

logger = get_logger(__name__)


def create_app(config: Optional[RootConfig] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = config or load_config()
    setup_logging(level=cfg.app.log_level)

    db = DatabaseManager(cfg.app.database_path)
    state_machine = PipelineStateMachine(db)

    templates_dir = Path(__file__).parent / "templates"
    templates = Jinja2Templates(directory=str(templates_dir))
    static_dir = Path(__file__).parent / "static"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        logger.info("Starting %s API", cfg.app.name)
        yield
        logger.info("Shutting down %s API", cfg.app.name)

    app = FastAPI(
        title=cfg.app.name,
        version="0.1.0",
        description=f"{cfg.app.name} - Football, Cricket & F1 Grounded AI Shorts",
        lifespan=lifespan,
    )

    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach shared instances to app state
    app.state.config = cfg
    app.state.db = db
    app.state.state_machine = state_machine

    # Register API routers
    app.include_router(discovery_router)
    app.include_router(sources_router)
    app.include_router(facts_router)
    app.include_router(script_router)
    app.include_router(voice_router)
    app.include_router(media_router)
    app.include_router(render_router)
    app.include_router(publish_router)

    @app.get("/", response_class=HTMLResponse)
    @app.get("/ui", response_class=HTMLResponse)
    async def get_dashboard(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request=request, name="index.html")

    @app.get("/manifest.webmanifest")
    async def get_web_manifest() -> FileResponse:
        return FileResponse(
            path=str(static_dir / "manifest.webmanifest"),
            media_type="application/manifest+json",
        )

    @app.get("/sw.js")
    async def get_service_worker() -> FileResponse:
        return FileResponse(
            path=str(static_dir / "sw.js"),
            media_type="application/javascript",
            headers={
                "Cache-Control": "no-cache",
                "Service-Worker-Allowed": "/",
            },
        )

    @app.get("/health")
    async def health_check() -> Dict[str, str]:
        return {
            "status": "healthy",
            "app": cfg.app.name,
            "env": cfg.app.env,
        }

    @app.get("/api/jobs", response_model=List[JobRecord])
    async def list_jobs(
        sport: Optional[SportType] = None,
        drafts_only: bool = Query(False, description="Exclude unchosen discovery pools and published shorts"),
        limit: int = Query(50, ge=1, le=200),
    ) -> List[JobRecord]:
        return db.list_jobs(limit=limit, sport=sport, drafts_only=drafts_only)

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    async def get_job(job_id: str) -> JobRecord:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.delete("/api/jobs/{job_id}")
    async def delete_job_draft(job_id: str) -> Dict[str, object]:
        """Discard a draft/job and clean up its database rows and local media/render files."""
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")

        latest_pub = db.get_latest_stage_run(job_id=job_id, stage_name=StageName.PUBLISH)
        if latest_pub and latest_pub.status == "COMPLETED":
            try:
                mp4_path = json.loads(latest_pub.output_json or "{}").get("mp4_path")
                if mp4_path:
                    Path(mp4_path).unlink(missing_ok=True)
            except Exception:
                pass

        shutil.rmtree(Path(cfg.app.assets_dir) / job_id, ignore_errors=True)
        shutil.rmtree(Path(cfg.app.renders_dir) / job_id, ignore_errors=True)
        deleted = db.delete_job(job_id)
        return {"deleted": deleted, "job_id": job_id}

    @app.get("/api/jobs/{job_id}/stages", response_model=List[StageRunRecord])
    async def get_job_stages(job_id: str) -> List[StageRunRecord]:
        stages = db.get_stage_runs_for_job(job_id)
        return stages

    @app.get("/api/jobs/{job_id}/snapshot")
    async def export_job_snapshot(job_id: str) -> Dict[str, object]:
        snapshot = db.export_job_snapshot(job_id)
        if not snapshot:
            raise HTTPException(status_code=404, detail="Job not found")
        return snapshot

    @app.post("/api/jobs/restore")
    async def restore_job_snapshots(
        payload: Dict[str, object] = Body(...),
        force: bool = Query(False),
    ) -> Dict[str, object]:
        snapshots = payload.get("snapshots")
        if not isinstance(snapshots, list):
            snapshots = [payload]

        restored_ids: List[str] = []
        skipped_ids: List[str] = []
        for snap in snapshots:
            if not isinstance(snap, dict):
                continue
            try:
                applied = db.restore_job_snapshot(
                    snap,
                    force=force,
                    verify_signature=cfg.autonomous.require_signed_snapshots,
                )
                jid = str((snap.get("job") or {}).get("job_id") or "")
                if jid:
                    (restored_ids if applied else skipped_ids).append(jid)
            except PermissionError as e:
                raise HTTPException(status_code=403, detail=str(e))
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))
        return {"restored": restored_ids, "skipped": skipped_ids}

    return app


app = create_app()

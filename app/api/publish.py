"""FastAPI endpoints for Milestone 10 MP4 Publishing & Grounded Metadata."""
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.publish_stage import PublishPipelineStage
from pipeline.state_machine import PipelineStateMachine
from schemas.config import RootConfig
from schemas.publish import PublishMetadata, PublishRequest, PublishResult

logger = get_logger(__name__)

router = APIRouter(prefix="/api/jobs", tags=["Publishing & Export"])


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_state_machine(request: Request) -> PipelineStateMachine:
    return request.app.state.state_machine


def get_config(request: Request) -> RootConfig:
    return request.app.state.config


@router.get("/{job_id}/publish-metadata", response_model=PublishMetadata)
async def get_publish_metadata(
    job_id: str,
    refresh: bool = Query(False, description="Force fresh regeneration of description and tags"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> PublishMetadata:
    """Build or preview grounded Shorts title, longer description, relevant tags, and credits."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = PublishPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        published_dir=cfg.app.published_dir,
    )
    if not refresh:
        existing = stage.get_publish_result(job_id)
        if existing:
            return existing.metadata

    try:
        return stage.build_metadata(job_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{job_id}/publish", response_model=PublishResult)
async def publish_job(
    job_id: str,
    payload: Optional[PublishRequest] = None,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> PublishResult:
    """Save approved MP4 into `published/`, store metadata, and transition job to PUBLISHED."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    req = payload or PublishRequest()
    stage = PublishPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        published_dir=cfg.app.published_dir,
    )
    try:
        return stage.publish_job(
            job_id=job_id,
            title_override=req.title,
            description_override=req.description,
            tags_override=req.tags,
            hashtags_override=req.hashtags,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Publishing failed for job %s: %s", job_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Publishing failed: {str(e)}")


@router.get("/{job_id}/publish", response_model=PublishResult)
async def get_publish_info(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> PublishResult:
    """Retrieve completed PublishResult for a job."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = PublishPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        published_dir=cfg.app.published_dir,
    )
    result = stage.get_publish_result(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Job has not been published yet")
    return result


@router.get("/{job_id}/published-video")
async def download_published_mp4(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> FileResponse:
    """Stream or download the published MP4 from the `published/` directory."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = PublishPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        published_dir=cfg.app.published_dir,
    )
    result = stage.get_publish_result(job_id)
    if not result or not Path(result.mp4_path).exists():
        raise HTTPException(status_code=404, detail="Published MP4 file not found")

    return FileResponse(
        path=str(result.mp4_path),
        media_type="video/mp4",
        filename=result.mp4_filename,
    )

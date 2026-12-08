"""FastAPI endpoints for Milestone 9 Video Rendering & Checkpoint 3 Video Approval."""
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.render_stage import RenderPipelineStage
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus
from schemas.config import RootConfig, is_serverless_env
from schemas.render import RenderRequest, RenderResult

logger = get_logger(__name__)

router = APIRouter(prefix="/api/jobs", tags=["Video Rendering & Approval"])


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_state_machine(request: Request) -> PipelineStateMachine:
    return request.app.state.state_machine


def get_config(request: Request) -> RootConfig:
    return request.app.state.config


@router.post("/{job_id}/render", response_model=RenderResult)
async def render_video(
    job_id: str,
    payload: Optional[RenderRequest] = None,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> RenderResult:
    """Assemble final 1080x1920 vertical MP4 short from media assets, voice audio, and ASS subtitles."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    opts = payload or RenderRequest()
    stage = RenderPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        assets_dir=cfg.app.assets_dir,
    )

    try:
        return await stage.render_video_for_job(
            job_id=job_id,
            fps=opts.fps,
            burn_subtitles=opts.burn_subtitles,
            ken_burns=opts.ken_burns,
            crf=opts.crf,
            preset=opts.preset,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Video rendering failed for job %s: %s", job_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Video rendering failed: {str(e)}")


@router.get("/{job_id}/render", response_model=RenderResult)
async def get_render_info(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> RenderResult:
    """Retrieve metadata and approval state for a rendered video."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = RenderPipelineStage(db=db, state_machine=sm, renders_dir=cfg.app.renders_dir)
    result = stage.get_render_result(job_id)
    if not result:
        raise HTTPException(status_code=404, detail="Video has not been rendered for this job yet")
    return result


async def _ensure_serverless_video(
    job_id: str,
    stage: RenderPipelineStage,
    result: Optional[RenderResult],
    db: DatabaseManager,
) -> Path:
    """Re-render /tmp MP4 on serverless container hop when DB has a completed RENDER run."""
    video_path = Path(result.video_path) if result else stage.renders_dir / job_id / f"short_{job_id}.mp4"
    if video_path.exists():
        return video_path
    if not is_serverless_env() or not result:
        return video_path
    job = db.get_job(job_id)
    if not job:
        return video_path
    prior_status = job.status
    rerendered = await stage.render_video_for_job(
        job_id=job_id,
        fps=min(result.fps or 30, 24),
        burn_subtitles=result.subtitles_burned,
        ken_burns=result.ken_burns,
        preset="ultrafast",
    )
    if prior_status in (JobStatus.VIDEO_APPROVED, JobStatus.PUBLISHED) and prior_status != db.get_job(job_id).status:
        db.update_job_status(job_id, prior_status)
    return Path(rerendered.video_path)


@router.get("/{job_id}/video")
async def get_rendered_video(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> FileResponse:
    """Stream or download the rendered 1080x1920 MP4 short."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = RenderPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        assets_dir=cfg.app.assets_dir,
    )
    result = stage.get_render_result(job_id)
    video_path = await _ensure_serverless_video(job_id, stage, result, db)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Rendered MP4 video file not found")

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename=f"sports_short_{job_id[:8]}.mp4",
    )


@router.post("/{job_id}/approve-video", response_model=RenderResult)
async def approve_video(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> RenderResult:
    """Human Checkpoint 3: Approve rendered vertical video and transition job to VIDEO_APPROVED."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = RenderPipelineStage(
        db=db,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
        assets_dir=cfg.app.assets_dir,
    )
    try:
        result = stage.get_render_result(job_id)
        await _ensure_serverless_video(job_id, stage, result, db)
        return stage.approve_video_checkpoint(job_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Video approval failed for job %s: %s", job_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Video approval failed: {str(e)}")

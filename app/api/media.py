"""FastAPI endpoints for Media Grounding (Wikimedia, Pexels, Pixabay, PIL Stat Cards)."""
import json
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.media_stage import MediaPipelineStage
from pipeline.state_machine import PipelineStateMachine
from schemas.common import StageName
from schemas.config import RootConfig, is_serverless_env
from schemas.media import MediaAsset, MediaStageResult


class ReplaceMediaRequest(BaseModel):
    query: Optional[str] = None
    provider: Optional[str] = "all"  # "all", "wikimedia", "pexels", "pixabay"
    media_type: Optional[str] = "photo"  # "photo", "stat_card", "graphic", or "cta_card"
    stat_value: Optional[str] = None
    stat_label: Optional[str] = None
    detail_text: Optional[str] = None

logger = get_logger(__name__)

router = APIRouter(prefix="/api/jobs", tags=["Media Grounding"])


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_state_machine(request: Request) -> PipelineStateMachine:
    return request.app.state.state_machine


def get_config(request: Request) -> RootConfig:
    return request.app.state.config


def _attach_inline_thumbnails(assets: List[MediaAsset], include_inline: bool = False) -> None:
    """Attach compact JPEG data URIs in serverless/inline mode so previews survive container hops."""
    if not (include_inline or is_serverless_env()):
        return
    for asset in assets:
        if not asset.thumbnail_data_url:
            asset.thumbnail_data_url = MediaPipelineStage.build_thumbnail_data_url(Path(asset.file_path))


@router.post("/{job_id}/generate-media", response_model=MediaStageResult)
async def generate_media(
    job_id: str,
    inline: bool = Query(False, description="Include base64 preview thumbnails in response"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> MediaStageResult:
    """Generate 1080x1920 grounded media assets (photos + PIL stat cards) for an approved script."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = MediaPipelineStage(db=db, state_machine=sm, assets_dir=cfg.app.assets_dir)
    try:
        result = await stage.process_media_for_job(job_id)
        _attach_inline_thumbnails(result.assets, include_inline=inline)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Media generation failed for job %s: %s", job_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Media generation failed: {str(e)}")


@router.get("/{job_id}/media", response_model=MediaStageResult)
async def get_media(
    job_id: str,
    inline: bool = Query(False, description="Include base64 preview thumbnails in response"),
    db: DatabaseManager = Depends(get_db),
) -> MediaStageResult:
    """Retrieve grounded media assets for a job."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    assets = db.get_media_assets_for_job(job_id)
    if not assets:
        raise HTTPException(status_code=404, detail="Media assets have not been generated for this job yet")

    _attach_inline_thumbnails(assets, include_inline=inline)
    total_duration = assets[-1].end_sec if assets else 0.0
    providers = sorted(list(set(a.source_provider for a in assets)))

    return MediaStageResult(
        job_id=job_id,
        assets=assets,
        total_assets=len(assets),
        total_duration_seconds=round(total_duration, 2),
        providers_used=providers,
    )


@router.get("/{job_id}/media/{beat_id}/image")
async def get_media_image(
    job_id: str,
    beat_id: int,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> FileResponse:
    """Stream or download the 1080x1920 image asset for a specific beat."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    asset = db.get_media_asset_for_beat(job_id, beat_id)
    if not asset:
        raise HTTPException(status_code=404, detail=f"No media asset found for beat {beat_id}")

    image_path = Path(asset.file_path)
    if not image_path.exists():
        stage = MediaPipelineStage(db=db, state_machine=sm, assets_dir=cfg.app.assets_dir)
        recovered = await stage.ensure_beat_image_on_disk(job_id, asset)
        if recovered and recovered.exists():
            asset.file_path = str(recovered)
            db.save_media_assets([asset])
            image_path = recovered
        else:
            raise HTTPException(status_code=404, detail=f"Media file on disk not found: {asset.file_path}")

    return FileResponse(
        path=str(image_path),
        media_type="image/jpeg",
        filename=image_path.name,
    )


@router.post("/{job_id}/media/{beat_id}/replace", response_model=MediaAsset)
async def replace_media_for_beat(
    job_id: str,
    beat_id: int,
    req: ReplaceMediaRequest,
    inline: bool = Query(False, description="Include base64 preview thumbnail in response"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> MediaAsset:
    """Manually search, customize, or replace the visual asset for a single beat."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    stage = MediaPipelineStage(db=db, state_machine=sm, assets_dir=cfg.app.assets_dir)
    try:
        updated = await stage.replace_beat_visual(
            job_id=job_id,
            beat_id=beat_id,
            query=req.query,
            provider=req.provider,
            media_type=req.media_type,
            stat_value=req.stat_value,
            stat_label=req.stat_label,
            detail_text=req.detail_text,
        )
        _attach_inline_thumbnails([updated], include_inline=inline)
        return updated
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Failed to replace media for beat %d: %s", beat_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to replace visual: {str(e)}")

"""Pydantic schemas for Milestone 9 video rendering and Checkpoint 3 video approval."""
from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field


class RenderSegment(BaseModel):
    """A single visual beat segment assembled into the final 9:16 vertical video."""
    beat_id: int
    image_path: str
    start_ms: int
    end_ms: int
    duration_seconds: float
    effect: str = "zoom_in"
    frames_dir: Optional[str] = None


class RenderRequest(BaseModel):
    """Optional configuration overrides when triggering a video render."""
    fps: int = Field(default=30, ge=15, le=60, description="Output video frame rate")
    burn_subtitles: bool = Field(default=True, description="Burn .ass subtitles into video stream")
    ken_burns: bool = Field(default=True, description="Apply subtle zoom motion to beat visuals")
    crf: int = Field(default=23, ge=16, le=32, description="x264 Constant Rate Factor (lower is higher quality)")
    preset: str = Field(default="veryfast", description="x264 encoding speed preset")


class RenderResult(BaseModel):
    """Output summary and approval state of a rendered 1080x1920 vertical short."""
    job_id: str
    video_path: str
    audio_path: str
    ass_path: Optional[str] = None
    duration_seconds: float
    file_size_bytes: int
    width: int = 1080
    height: int = 1920
    fps: int = 30
    subtitles_burned: bool = True
    ken_burns: bool = True
    segments_count: int
    segments: List[RenderSegment] = Field(default_factory=list)
    is_approved: bool = False
    approved_at: Optional[str] = None
    rendered_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

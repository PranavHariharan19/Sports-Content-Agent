"""Pydantic schemas for Milestone 10 MP4 publishing & grounded metadata."""
from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field


class PublishMetadata(BaseModel):
    """Grounded Shorts title, detailed description, relevant tags, and credits."""
    job_id: str
    effective_sport: str = "football"
    title: str = Field(..., min_length=1, max_length=100)
    description: str
    tags: List[str] = Field(default_factory=list)
    hashtags: List[str] = Field(default_factory=list)
    source_credits: List[str] = Field(default_factory=list)
    media_credits: List[str] = Field(default_factory=list)
    audit_summary: str = ""


class PublishRequest(BaseModel):
    """Optional user overrides when finalizing the MP4 into published/."""
    title: Optional[str] = Field(default=None, max_length=100)
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    hashtags: Optional[List[str]] = None


class PublishResult(BaseModel):
    """Output summary of the published MP4 file and metadata."""
    job_id: str
    mp4_path: str
    mp4_filename: str
    mp4_size_bytes: int
    metadata_path: str
    metadata: PublishMetadata
    published_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

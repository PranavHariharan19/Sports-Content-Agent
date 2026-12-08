"""Zero-cost YouTube Data API v3 Uploader (with containsSyntheticMedia) and Analytics Sync."""
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from schemas.publish import PublishMetadata

logger = get_logger(__name__)

TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
ANALYTICS_URL = "https://youtubeanalytics.googleapis.com/v2/reports"


class YouTubeClient:
    """Handles $0 Google OAuth uploads (status.containsSyntheticMedia) and YouTube Analytics feedback."""

    def __init__(self, db: DatabaseManager, timeout: float = 60.0):
        self.db = db
        self.timeout = timeout

    @staticmethod
    def build_video_resource(
        metadata: PublishMetadata,
        contains_synthetic_media: bool,
        privacy_status: str = "private",
    ) -> Dict[str, Any]:
        """Construct the YouTube Data API v3 `videos.insert` JSON resource."""
        return {
            "snippet": {
                "title": metadata.title[:100],
                "description": metadata.description[:5000],
                "tags": metadata.tags[:15],
                "categoryId": "17",  # Sports category
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": bool(contains_synthetic_media),
            },
        }

    @staticmethod
    def has_oauth_credentials() -> bool:
        return bool(
            os.getenv("YOUTUBE_CLIENT_ID")
            and os.getenv("YOUTUBE_CLIENT_SECRET")
            and os.getenv("YOUTUBE_REFRESH_TOKEN")
        )

    async def refresh_access_token(self) -> str:
        """Exchange refresh token for a short-lived Google OAuth access token."""
        payload = {
            "client_id": os.environ["YOUTUBE_CLIENT_ID"],
            "client_secret": os.environ["YOUTUBE_CLIENT_SECRET"],
            "refresh_token": os.environ["YOUTUBE_REFRESH_TOKEN"],
            "grant_type": "refresh_token",
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(TOKEN_URL, data=payload)
            resp.raise_for_status()
            token = resp.json().get("access_token")
        if not token:
            raise RuntimeError("Google OAuth2 response did not include access_token")
        return str(token)

    async def upload_short(
        self,
        mp4_path: Path,
        metadata: PublishMetadata,
        contains_synthetic_media: bool,
        dry_run: bool = True,
        privacy_status: str = "private",
    ) -> Dict[str, Any]:
        """Stage or upload a Short to YouTube with explicit `containsSyntheticMedia` flag."""
        resource = self.build_video_resource(
            metadata=metadata,
            contains_synthetic_media=contains_synthetic_media,
            privacy_status=privacy_status,
        )

        if dry_run or not self.has_oauth_credentials():
            staging_path = mp4_path.with_suffix(".youtube_payload.json")
            staging_path.write_text(json.dumps(resource, indent=2), encoding="utf-8")
            logger.info("YouTube dry-run staged payload at %s (synthetic=%s)", staging_path, contains_synthetic_media)
            return {
                "uploaded": False,
                "dry_run": True,
                "staging_payload_path": str(staging_path),
                "resource": resource,
                "video_id": None,
            }

        token = await self.refresh_access_token()
        boundary = "sports_content_studio_multipart_boundary"
        meta_bytes = json.dumps(resource).encode("utf-8")
        video_bytes = mp4_path.read_bytes()

        body = (
            f"--{boundary}\r\n"
            "Content-Type: application/json; charset=UTF-8\r\n\r\n"
        ).encode("utf-8") + meta_bytes + (
            f"\r\n--{boundary}\r\n"
            "Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8") + video_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/related; boundary={boundary}",
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{UPLOAD_URL}?uploadType=multipart&part=snippet,status",
                content=body,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        return {
            "uploaded": True,
            "dry_run": False,
            "video_id": data.get("id"),
            "resource": resource,
        }

    def ingest_analytics_record(
        self,
        video_id: str,
        job_id: str,
        sport: str,
        format_id: str,
        views: int,
        avg_view_percentage: float,
        ctr: float = 0.0,
        subscribers_gained: int = 0,
        insight_type: Optional[str] = None,
    ) -> None:
        """Record YouTube Analytics performance metrics to feed FormatRouter & Ranking."""
        self.db.save_analytics_snapshot(
            {
                "video_id": video_id,
                "job_id": job_id,
                "sport": sport,
                "format_id": format_id,
                "insight_type": insight_type,
                "views": views,
                "avg_view_percentage": avg_view_percentage,
                "ctr": ctr,
                "subscribers_gained": subscribers_gained,
            }
        )

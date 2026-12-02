"""Integration tests for Milestone 9 Video Rendering & Checkpoint 3 FastAPI endpoints."""
from pathlib import Path
import struct
import wave
from fastapi.testclient import TestClient
from PIL import Image

from pipeline.db import DatabaseManager
from schemas.common import JobStatus, SportType
from schemas.media import MediaAsset, MediaType


def _make_sample_jpg(path: Path, color=(20, 40, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1080, 1920), color=color)
    img.save(path, "JPEG", quality=85)


def _make_silent_wav(path: Path, duration_sec: float = 0.8, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_frames, *([0] * num_frames)))


def _make_ass_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,70,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,8,4,2,60,60,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:00.80,Default,,0,0,0,,TEST CAPTION
""",
        encoding="utf-8",
    )


def _seed_media_ready_job(client: TestClient, job_id: str) -> None:
    db: DatabaseManager = client.app.state.db
    renders_dir = Path(client.app.state.config.app.renders_dir)
    assets_dir = Path(client.app.state.config.app.assets_dir)

    db.create_job(job_id=job_id, sport=SportType.CRICKET)
    db.update_job_status(job_id, JobStatus.MEDIA_READY)

    img1 = assets_dir / job_id / "beat_1.jpg"
    img2 = assets_dir / job_id / "beat_2.jpg"
    _make_sample_jpg(img1, color=(15, 75, 45))
    _make_sample_jpg(img2, color=(30, 50, 90))

    db.save_media_assets(
        [
            MediaAsset(
                asset_id=f"m_{job_id}_1",
                job_id=job_id,
                beat_id=1,
                media_type=MediaType.PHOTO,
                file_path=str(img1),
                source_provider="wikimedia",
                headline="Hook",
                caption_text="Beat 1 caption",
                start_ms=0,
                end_ms=400,
                duration_seconds=0.4,
            ),
            MediaAsset(
                asset_id=f"m_{job_id}_2",
                job_id=job_id,
                beat_id=2,
                media_type=MediaType.PHOTO,
                file_path=str(img2),
                source_provider="pexels",
                headline="Action",
                caption_text="Beat 2 caption",
                start_ms=400,
                end_ms=800,
                duration_seconds=0.4,
            ),
        ]
    )

    job_render_dir = renders_dir / job_id
    _make_silent_wav(job_render_dir / "voice.wav", duration_sec=0.8)
    _make_ass_file(job_render_dir / f"captions_{job_id}.ass")


def test_render_video_and_checkpoint3_approval_api(test_client: TestClient):
    """Test POST /render, GET /render, GET /video, and POST /approve-video."""
    job_id = "api-render-job-1"
    _seed_media_ready_job(test_client, job_id)

    # Not yet rendered -> 404
    pre_res = test_client.get(f"/api/jobs/{job_id}/render")
    assert pre_res.status_code == 404

    # Trigger render
    render_res = test_client.post(
        f"/api/jobs/{job_id}/render",
        json={"fps": 15, "burn_subtitles": True, "ken_burns": False, "preset": "ultrafast"},
    )
    assert render_res.status_code == 200
    data = render_res.json()
    assert data["job_id"] == job_id
    assert data["width"] == 1080
    assert data["height"] == 1920
    assert data["subtitles_burned"] is True
    assert data["file_size_bytes"] > 1000
    assert data["is_approved"] is False

    # Verify job status updated to RENDERED
    job_res = test_client.get(f"/api/jobs/{job_id}")
    assert job_res.status_code == 200
    assert job_res.json()["status"] == "RENDERED"

    # Stream rendered MP4
    video_res = test_client.get(f"/api/jobs/{job_id}/video")
    assert video_res.status_code == 200
    assert video_res.headers["content-type"] == "video/mp4"
    assert len(video_res.content) == data["file_size_bytes"]

    # Checkpoint 3 Approval
    approve_res = test_client.post(f"/api/jobs/{job_id}/approve-video")
    assert approve_res.status_code == 200
    approved_data = approve_res.json()
    assert approved_data["is_approved"] is True
    assert approved_data["approved_at"] is not None

    # GET /render reflects approval & job status is VIDEO_APPROVED
    info_res = test_client.get(f"/api/jobs/{job_id}/render")
    assert info_res.status_code == 200
    assert info_res.json()["is_approved"] is True
    assert test_client.get(f"/api/jobs/{job_id}").json()["status"] == "VIDEO_APPROVED"


def test_render_validation_and_404_guards(test_client: TestClient):
    """Verify render & approve endpoints enforce prerequisites and 404 on unknown jobs."""
    assert test_client.post("/api/jobs/unknown/render").status_code == 404
    assert test_client.post("/api/jobs/unknown/approve-video").status_code == 404
    assert test_client.get("/api/jobs/unknown/video").status_code == 404

    db: DatabaseManager = test_client.app.state.db
    db.create_job(job_id="early-job", sport=SportType.F1)
    assert test_client.post("/api/jobs/early-job/render").status_code == 400
    assert test_client.post("/api/jobs/early-job/approve-video").status_code == 400


def test_dashboard_includes_milestone9_render_controls(test_client: TestClient):
    """Verify SPA dashboard contains Milestone 9 rendering & Checkpoint 3 controls."""
    html = test_client.get("/").text
    assert 'id="renderSection"' in html
    assert 'id="renderedVideoPlayer"' in html
    assert 'id="approveVideoBtn"' in html
    assert "async function renderVideo()" in html
    assert "async function approveVideo()" in html

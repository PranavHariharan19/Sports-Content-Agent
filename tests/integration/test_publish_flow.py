"""Integration tests for Milestone 10 MP4 Publishing & Grounded Metadata API + UI."""
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image

from pipeline.db import DatabaseManager
from schemas.common import CorroborationStatus, FactType, JobStatus, SourceTier, SportType, StageName
from schemas.facts import ExtractedFact
from schemas.media import MediaAsset, MediaType
from schemas.render import RenderResult, RenderSegment
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.sources import StoredSource


def _seed_ready_for_publish(client: TestClient, job_id: str) -> None:
    db: DatabaseManager = client.app.state.db
    renders_dir = Path(client.app.state.config.app.renders_dir)
    assets_dir = Path(client.app.state.config.app.assets_dir)

    job_render_dir = renders_dir / job_id
    job_render_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_render_dir / f"short_{job_id}.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 512)

    thumb_path = assets_dir / job_id / "beat_1.jpg"
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1080, 1920), color=(180, 30, 30)).save(thumb_path, "JPEG")

    db.create_job(job_id=job_id, sport=SportType.F1)
    db.update_job_status(job_id, JobStatus.VIDEO_APPROVED)

    db.save_source(
        StoredSource(
            source_id=f"src_{job_id}",
            job_id=job_id,
            url="https://api.jolpi.ca/ergast/f1/current/driverStandings.json",
            domain="api.jolpi.ca",
            source_tier=SourceTier.TIER_1,
            cleaned_text="Verstappen leads standings by 44 points after Silverstone Grand Prix.",
        )
    )
    db.save_facts(
        [
            ExtractedFact(
                fact_id=f"f_{job_id}",
                job_id=job_id,
                claim="Max Verstappen leads F1 standings by 44 points after Silverstone",
                fact_type=FactType.RANKING,
                normalized_entities=["Max Verstappen", "Silverstone"],
                normalized_value="44 points",
                source_id=f"src_{job_id}",
                evidence_quote="Verstappen leads standings by 44 points after Silverstone Grand Prix",
                source_tier=SourceTier.TIER_1,
                corroboration_status=CorroborationStatus.VERIFIED,
            )
        ]
    )
    db.save_script(
        GeneratedScript(
            script_id=f"scr_{job_id}",
            job_id=job_id,
            headline="Verstappen Extends F1 Lead at Silverstone",
            beats=[
                ScriptBeat(
                    beat_id=1,
                    beat_type=BeatType.HOOK,
                    spoken_text="Max Verstappen just tightened his grip on the title race at Silverstone!",
                    is_factual=False,
                ),
                ScriptBeat(
                    beat_id=2,
                    beat_type=BeatType.FACTUAL_BEAT,
                    spoken_text="He now leads the drivers championship by 44 points.",
                    cited_fact_ids=[f"f_{job_id}"],
                    is_factual=True,
                ),
            ],
            is_approved=True,
        )
    )
    db.save_media_assets(
        [
            MediaAsset(
                asset_id=f"m_{job_id}_1",
                job_id=job_id,
                beat_id=1,
                media_type=MediaType.PHOTO,
                file_path=str(thumb_path),
                source_provider="wikimedia",
                attribution="Wikimedia Commons // Silverstone Circuit.jpg",
                headline="Silverstone",
                caption_text="Hook",
                start_ms=0,
                end_ms=4000,
                duration_seconds=4.0,
            )
        ]
    )
    render_res = RenderResult(
        job_id=job_id,
        video_path=str(video_path),
        audio_path=str(job_render_dir / "voice.mp3"),
        ass_path=None,
        duration_seconds=4.0,
        file_size_bytes=video_path.stat().st_size,
        segments_count=1,
        segments=[
            RenderSegment(
                beat_id=1,
                image_path=str(thumb_path),
                start_ms=0,
                end_ms=4000,
                duration_seconds=4.0,
            )
        ],
        is_approved=True,
    )
    db.record_stage_run(
        job_id=job_id,
        stage_name=StageName.RENDER,
        input_data={},
        output_data=render_res.model_dump(mode="json"),
        status="COMPLETED",
    )


def test_publish_endpoints_save_mp4_to_published_dir(test_client: TestClient):
    """Verify preview metadata, MP4 creation inside published/, and streaming published MP4."""
    job_id = "api-pub-job-1"
    _seed_ready_for_publish(test_client, job_id)
    published_dir = Path(test_client.app.state.config.app.published_dir)

    assert test_client.get(f"/api/jobs/{job_id}/publish").status_code == 404

    meta_res = test_client.get(f"/api/jobs/{job_id}/publish-metadata")
    assert meta_res.status_code == 200
    meta = meta_res.json()
    assert meta["title"] == "Verstappen Extends F1 Lead at Silverstone"
    assert "Max Verstappen" in meta["tags"]
    assert "#F1" in meta["hashtags"]
    assert "Key Highlights:" in meta["description"]
    assert "Verified Sources:" not in meta["description"]
    assert "Visual Credits:" not in meta["description"]

    pub_res = test_client.post(
        f"/api/jobs/{job_id}/publish",
        json={"title": "F1 Title Fight Update", "tags": ["Max Verstappen", "F1"], "hashtags": ["#Shorts", "#F1"]},
    )
    assert pub_res.status_code == 200
    pub_data = pub_res.json()
    assert pub_data["metadata"]["title"] == "F1 Title Fight Update"
    assert Path(pub_data["mp4_path"]).parent == published_dir
    assert Path(pub_data["mp4_path"]).exists()

    assert test_client.get(f"/api/jobs/{job_id}").json()["status"] == "PUBLISHED"
    assert test_client.get(f"/api/jobs/{job_id}/publish").status_code == 200

    mp4_res = test_client.get(f"/api/jobs/{job_id}/published-video")
    assert mp4_res.status_code == 200
    assert mp4_res.headers["content-type"] == "video/mp4"
    assert len(mp4_res.content) == pub_data["mp4_size_bytes"]


def test_publish_400_and_404_guards(test_client: TestClient):
    """Verify publish endpoints enforce status & 404 guards."""
    assert test_client.get("/api/jobs/missing/publish-metadata").status_code == 404
    assert test_client.post("/api/jobs/missing/publish").status_code == 404
    assert test_client.get("/api/jobs/missing/published-video").status_code == 404

    db: DatabaseManager = test_client.app.state.db
    db.create_job(job_id="not-approved", sport=SportType.FOOTBALL)
    assert test_client.post("/api/jobs/not-approved/publish").status_code == 400


def test_dashboard_includes_publish_mp4_tags_and_conflicts_ui(test_client: TestClient):
    """Verify SPA exposes Milestone 10 MP4 publish fields, tags, job switcher, and conflicts panel."""
    html = test_client.get("/").text
    assert 'id="publishSection"' in html
    assert 'id="publishTags"' in html
    assert 'id="publishHashtags"' in html
    assert 'id="downloadPublishedMp4Btn"' in html
    assert 'id="jobHistorySelect"' in html
    assert 'id="conflictsPanel"' in html
    assert "async function publishReleaseBundle()" in html
    assert "async function loadJobById(" in html
    assert "async function resolveConflict(" in html

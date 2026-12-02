"""Unit tests for Milestone 10 PublishPipelineStage (MP4 in published/ + rich metadata)."""
import json
from pathlib import Path
import pytest
from PIL import Image

from pipeline.db import DatabaseManager
from pipeline.publish_stage import PublishPipelineStage
from schemas.common import CorroborationStatus, FactType, JobStatus, SourceTier, SportType, StageName
from schemas.facts import ExtractedFact
from schemas.media import MediaAsset, MediaType
from schemas.render import RenderResult, RenderSegment
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.sources import StoredSource


def _seed_video_approved_job(
    db: DatabaseManager,
    tmp_path: Path,
    job_id: str = "pub-unit-1",
    stored_sport: SportType = SportType.FOOTBALL,
):
    renders_dir = tmp_path / "renders"
    published_dir = tmp_path / "published"
    job_render_dir = renders_dir / job_id
    job_render_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_render_dir / f"short_{job_id}.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 512)
    ass_path = job_render_dir / f"captions_{job_id}.ass"
    ass_path.write_text("[Script Info]\nTitle: Test\n", encoding="utf-8")

    thumb_path = tmp_path / "assets" / job_id / "beat_1.jpg"
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (1080, 1920), color=(25, 80, 140)).save(thumb_path, "JPEG")

    db.create_job(job_id=job_id, sport=stored_sport)
    db.update_job_status(job_id, JobStatus.VIDEO_APPROVED)

    db.save_source(
        StoredSource(
            source_id=f"src_{job_id}",
            job_id=job_id,
            url="https://www.skysports.com/cricket/news/12040/new-zealand-india-draw",
            domain="skysports.com",
            source_tier=SourceTier.TIER_2,
            cleaned_text="New Zealand and India drew the second Test match in Christchurch after KL Rahul scored 72.",
        )
    )
    db.save_facts(
        [
            ExtractedFact(
                fact_id=f"fact_{job_id}_1",
                job_id=job_id,
                claim="New Zealand and India drew their two-Test series in Christchurch",
                fact_type=FactType.SCORE,
                normalized_entities=["New Zealand", "India", "Christchurch"],
                normalized_value="draw",
                source_id=f"src_{job_id}",
                evidence_quote="New Zealand and India drew the second Test match in Christchurch",
                source_tier=SourceTier.TIER_2,
                corroboration_status=CorroborationStatus.VERIFIED,
            ),
            ExtractedFact(
                fact_id=f"fact_{job_id}_2",
                job_id=job_id,
                claim="KL Rahul scored 72 runs for India",
                fact_type=FactType.NUMBER,
                normalized_entities=["KL Rahul"],
                normalized_value="72",
                source_id=f"src_{job_id}",
                evidence_quote="KL Rahul scored 72",
                source_tier=SourceTier.TIER_2,
                corroboration_status=CorroborationStatus.REPORTED,
            ),
        ]
    )
    db.save_script(
        GeneratedScript(
            script_id=f"scr_{job_id}",
            job_id=job_id,
            headline="India draw series in New Zealand as rain scuppers second Test finish",
            beats=[
                ScriptBeat(
                    beat_id=1,
                    beat_type=BeatType.HOOK,
                    spoken_text="Rain completely wrecks the final day as India and New Zealand share the Test series!",
                    is_factual=False,
                ),
                ScriptBeat(
                    beat_id=2,
                    beat_type=BeatType.FACTUAL_BEAT,
                    spoken_text="KL Rahul anchored India with 72 runs in Christchurch before heavy rain ended play.",
                    cited_fact_ids=[f"fact_{job_id}_1", f"fact_{job_id}_2"],
                    is_factual=True,
                ),
            ],
            is_approved=True,
            override_logs=[{"action": "approve_force", "beat_id": 1}],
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
                attribution="Wikimedia Commons // Trent Bridge.jpg",
                headline="New Zealand Cricket",
                caption_text="Hook",
                start_ms=0,
                end_ms=5000,
                duration_seconds=5.0,
            )
        ]
    )

    render_res = RenderResult(
        job_id=job_id,
        video_path=str(video_path),
        audio_path=str(job_render_dir / "voice.mp3"),
        ass_path=str(ass_path),
        duration_seconds=10.0,
        file_size_bytes=video_path.stat().st_size,
        segments_count=1,
        segments=[
            RenderSegment(
                beat_id=1,
                image_path=str(thumb_path),
                start_ms=0,
                end_ms=5000,
                duration_seconds=5.0,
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
    return renders_dir, published_dir


def test_publish_requires_video_approved_status(db_manager: DatabaseManager, tmp_path: Path):
    """Fail-closed: publishing must reject jobs not yet in VIDEO_APPROVED status."""
    renders_dir, published_dir = _seed_video_approved_job(db_manager, tmp_path, job_id="pub-guard")
    db_manager.update_job_status("pub-guard", JobStatus.RENDERED)

    stage = PublishPipelineStage(db_manager, renders_dir=str(renders_dir), published_dir=str(published_dir))
    with pytest.raises(ValueError, match="VIDEO_APPROVED"):
        stage.publish_job("pub-guard")


def test_publish_saves_mp4_in_published_with_relevant_tags_and_long_description(
    db_manager: DatabaseManager, tmp_path: Path
):
    """Verify MP4 is saved cleanly in published/ with inferred cricket tags and longer description."""
    renders_dir, published_dir = _seed_video_approved_job(
        db_manager, tmp_path, job_id="pub-ok", stored_sport=SportType.FOOTBALL
    )
    stage = PublishPipelineStage(db_manager, renders_dir=str(renders_dir), published_dir=str(published_dir))

    meta = stage.build_metadata("pub-ok")
    assert meta.effective_sport == "cricket"
    assert "#Cricket" in meta.hashtags
    assert "#Football" not in meta.hashtags
    assert "KL Rahul" in meta.tags
    assert "Test Cricket" in meta.tags
    assert "Key Highlights:" in meta.description
    assert "KL Rahul anchored India with 72 runs" in meta.description
    assert "Verified Sources:" not in meta.description
    assert "Visual Credits:" not in meta.description
    assert "https://www.skysports.com" not in meta.description
    assert "Wikimedia Commons" not in meta.description
    assert len(meta.description) > 250

    res = stage.publish_job("pub-ok")
    mp4_file = Path(res.mp4_path)
    assert mp4_file.exists()
    assert mp4_file.parent == published_dir
    assert mp4_file.suffix == ".mp4"
    assert list(published_dir.iterdir()) == [mp4_file]  # Only MP4 files in published/
    assert Path(res.metadata_path).exists()
    assert db_manager.get_job("pub-ok").status == JobStatus.PUBLISHED

    # Updating already PUBLISHED job preserves status cleanly
    updated = stage.publish_job("pub-ok", title_override="Custom Title", tags_override=["Cricket", "INDvsNZ"])
    assert updated.metadata.title == "Custom Title"
    assert updated.metadata.tags == ["Cricket", "INDvsNZ"]
    assert db_manager.get_job("pub-ok").status == JobStatus.PUBLISHED

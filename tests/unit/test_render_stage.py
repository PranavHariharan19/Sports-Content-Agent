"""Unit tests for Milestone 9 FFmpeg RenderPipelineStage."""
import math
from pathlib import Path
import struct
import wave
import pytest
from PIL import Image

from pipeline.db import DatabaseManager
from pipeline.render_stage import RenderPipelineStage, _escape_ffmpeg_filter_path, resolve_ffmpeg_exe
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


def test_resolve_ffmpeg_exe_available():
    """Bundled imageio-ffmpeg or system ffmpeg must be resolvable."""
    exe = resolve_ffmpeg_exe()
    assert Path(exe).exists()


def test_escape_ffmpeg_filter_path():
    """Special FFmpeg filter characters in paths should be escaped cleanly."""
    escaped = _escape_ffmpeg_filter_path(Path("/tmp/a:b[1]/captions.ass"))
    assert "\\:" in escaped
    assert "\\[" in escaped
    assert "\\]" in escaped


def test_build_ffmpeg_command_options(db_manager: DatabaseManager, tmp_path: Path):
    """Verify Ken Burns, subtitle burn-in, and faststart flags in generated FFmpeg CLI."""
    stage = RenderPipelineStage(db_manager, renders_dir=str(tmp_path / "renders"))
    img1 = tmp_path / "beat_1.jpg"
    img2 = tmp_path / "beat_2.jpg"
    _make_sample_jpg(img1)
    _make_sample_jpg(img2)
    audio = tmp_path / "renders" / "job1" / "voice.wav"
    _make_silent_wav(audio, 1.0)
    ass = tmp_path / "renders" / "job1" / "captions_job1.ass"
    _make_ass_file(ass)

    assets = [
        MediaAsset(
            asset_id="a1",
            job_id="job1",
            beat_id=1,
            media_type=MediaType.PHOTO,
            file_path=str(img1),
            source_provider="wikimedia",
            headline="H1",
            caption_text="C1",
            start_ms=0,
            end_ms=500,
            duration_seconds=0.5,
        ),
        MediaAsset(
            asset_id="a2",
            job_id="job1",
            beat_id=2,
            media_type=MediaType.STAT_CARD,
            file_path=str(img2),
            source_provider="pil_stat_card",
            headline="43",
            caption_text="C2",
            start_ms=500,
            end_ms=1000,
            duration_seconds=0.5,
        ),
    ]
    segments, dur = stage._build_segments(assets, voice_duration=1.2)
    assert math.isclose(dur, 1.25, rel_tol=0.05)
    assert segments[0].effect == "zoom_in"
    assert segments[1].effect == "subtle_zoom"

    cmd = stage.build_ffmpeg_command(
        segments=segments,
        audio_path=audio,
        output_path=tmp_path / "out.mp4",
        ass_path=ass,
        fps=24,
        burn_subtitles=True,
        ken_burns=True,
    )
    joined = " ".join(cmd)
    assert "zoompan=" in joined
    assert "setpts=PTS-STARTPTS" in joined
    assert "-loop 1" not in joined
    assert "ass='" in joined
    assert "+faststart" in joined
    assert "libx264" in joined


async def test_real_ffmpeg_multi_beat_ken_burns_transitions_all_images(
    db_manager: DatabaseManager, tmp_path: Path
):
    """Verify multi-beat Ken Burns render displays distinct beat visuals across timestamps."""
    import subprocess

    job_id = "render-multibeat-kb"
    db_manager.create_job(job_id=job_id, sport=SportType.FOOTBALL)
    db_manager.update_job_status(job_id, JobStatus.MEDIA_READY)

    img1 = tmp_path / "assets" / job_id / "beat_1.jpg"
    img2 = tmp_path / "assets" / job_id / "beat_2.jpg"
    _make_sample_jpg(img1, color=(20, 40, 220))   # Distinct blue
    _make_sample_jpg(img2, color=(220, 30, 30))   # Distinct red

    db_manager.save_media_assets(
        [
            MediaAsset(
                asset_id="kb1",
                job_id=job_id,
                beat_id=1,
                media_type=MediaType.PHOTO,
                file_path=str(img1),
                source_provider="wikimedia",
                headline="Beat 1",
                caption_text="First beat",
                start_ms=0,
                end_ms=500,
                duration_seconds=0.5,
            ),
            MediaAsset(
                asset_id="kb2",
                job_id=job_id,
                beat_id=2,
                media_type=MediaType.PHOTO,
                file_path=str(img2),
                source_provider="wikimedia",
                headline="Beat 2",
                caption_text="Second beat",
                start_ms=500,
                end_ms=1000,
                duration_seconds=0.5,
            ),
        ]
    )

    render_dir = tmp_path / "renders" / job_id
    _make_silent_wav(render_dir / "voice.wav", duration_sec=1.0)

    stage = RenderPipelineStage(db_manager, renders_dir=str(tmp_path / "renders"))
    result = await stage.render_video_for_job(
        job_id=job_id,
        fps=15,
        burn_subtitles=False,
        ken_burns=True,
        preset="ultrafast",
    )

    ffmpeg = resolve_ffmpeg_exe()
    f1 = tmp_path / "frame1.png"
    f2 = tmp_path / "frame2.png"
    subprocess.run([ffmpeg, "-y", "-ss", "0.2", "-i", result.video_path, "-frames:v", "1", str(f1)], capture_output=True, check=True)
    subprocess.run([ffmpeg, "-y", "-ss", "0.75", "-i", result.video_path, "-frames:v", "1", str(f2)], capture_output=True, check=True)

    p1 = Image.open(f1).getpixel((540, 960))
    p2 = Image.open(f2).getpixel((540, 960))
    assert p1[2] > p1[0] + 80  # Beat 1 frame is blue-dominant
    assert p2[0] > p2[2] + 80  # Beat 2 frame is red-dominant


async def test_real_ffmpeg_render_end_to_end(db_manager: DatabaseManager, tmp_path: Path):
    """Run a real short FFmpeg render (2 beats + WAV + ASS subtitles) and verify MP4 output."""
    job_id = "render-real-01"
    db_manager.create_job(job_id=job_id, sport=SportType.FOOTBALL)
    db_manager.update_job_status(job_id, JobStatus.MEDIA_READY)

    img1 = tmp_path / "assets" / job_id / "beat_1.jpg"
    img2 = tmp_path / "assets" / job_id / "beat_2.jpg"
    _make_sample_jpg(img1, color=(10, 60, 110))
    _make_sample_jpg(img2, color=(90, 20, 40))

    db_manager.save_media_assets(
        [
            MediaAsset(
                asset_id="m1",
                job_id=job_id,
                beat_id=1,
                media_type=MediaType.PHOTO,
                file_path=str(img1),
                source_provider="wikimedia",
                headline="Beat 1",
                caption_text="Opening line",
                start_ms=0,
                end_ms=400,
                duration_seconds=0.4,
            ),
            MediaAsset(
                asset_id="m2",
                job_id=job_id,
                beat_id=2,
                media_type=MediaType.STAT_CARD,
                file_path=str(img2),
                source_provider="pil_stat_card",
                headline="43",
                caption_text="Record broken",
                start_ms=400,
                end_ms=800,
                duration_seconds=0.4,
            ),
        ]
    )

    render_dir = tmp_path / "renders" / job_id
    _make_silent_wav(render_dir / "voice.wav", duration_sec=0.8)
    _make_ass_file(render_dir / f"captions_{job_id}.ass")

    stage = RenderPipelineStage(db_manager, renders_dir=str(tmp_path / "renders"))
    result = await stage.render_video_for_job(
        job_id=job_id,
        fps=15,
        burn_subtitles=True,
        ken_burns=False,
        preset="ultrafast",
    )

    out_file = Path(result.video_path)
    assert out_file.exists()
    assert result.file_size_bytes > 1000
    assert result.subtitles_burned is True
    assert result.segments_count == 2
    assert db_manager.get_job(job_id).status == JobStatus.RENDERED

    approved = stage.approve_video_checkpoint(job_id)
    assert approved.is_approved is True
    assert approved.approved_at is not None
    assert db_manager.get_job(job_id).status == JobStatus.VIDEO_APPROVED


def test_build_ffmpeg_command_uses_cta_frame_sequence(db_manager: DatabaseManager, tmp_path: Path):
    """Verify MediaType.GRAPHIC assigns cta_animate and feeds PNG frame pattern to FFmpeg."""
    from schemas.render import RenderSegment

    stage = RenderPipelineStage(db_manager, renders_dir=str(tmp_path / "renders"))
    img1 = tmp_path / "beat_1.jpg"
    cta_img = tmp_path / "beat_2.jpg"
    _make_sample_jpg(img1)
    _make_sample_jpg(cta_img)
    audio = tmp_path / "renders" / "job_cta" / "voice.wav"
    _make_silent_wav(audio, 1.0)

    segments, _ = stage._build_segments(
        [
            MediaAsset(
                asset_id="a1", job_id="job_cta", beat_id=1, media_type=MediaType.PHOTO,
                file_path=str(img1), source_provider="wikimedia", headline="H1", caption_text="C1",
                start_ms=0, end_ms=500, duration_seconds=0.5,
            ),
            MediaAsset(
                asset_id="a2", job_id="job_cta", beat_id=2, media_type=MediaType.GRAPHIC,
                file_path=str(cta_img), source_provider="pil_cta_card", headline="Like & Subscribe CTA",
                caption_text="Hit like and subscribe!", start_ms=500, end_ms=1000, duration_seconds=0.5,
            ),
        ],
        voice_duration=1.0,
    )
    assert segments[1].effect == "cta_animate"

    frames_dir = tmp_path / "cta_frames"
    frames_dir.mkdir()
    segments[1].frames_dir = str(frames_dir)

    cmd = stage.build_ffmpeg_command(
        segments=segments,
        audio_path=audio,
        output_path=tmp_path / "out.mp4",
        fps=24,
        burn_subtitles=False,
        ken_burns=True,
    )
    cmd_str = " ".join(cmd)
    assert "-framerate 24" in cmd_str
    assert "frame_%04d.png" in cmd_str


@pytest.mark.asyncio
async def test_render_video_real_ffmpeg_with_animated_cta(db_manager: DatabaseManager, tmp_path: Path):
    """End-to-end FFmpeg render mixing PHOTO beat + animated Like & Subscribe CTA sequence and cleaning temp frames."""
    import subprocess
    from PIL import ImageChops

    job_id = "render-cta-01"
    db_manager.create_job(job_id=job_id, sport=SportType.F1)
    db_manager.update_job_status(job_id, JobStatus.MEDIA_READY)

    img1 = tmp_path / "assets" / job_id / "beat_1.jpg"
    cta_img = tmp_path / "assets" / job_id / "beat_2.jpg"
    _make_sample_jpg(img1, color=(20, 40, 90))
    _make_sample_jpg(cta_img, color=(40, 10, 20))

    db_manager.save_media_assets([
        MediaAsset(
            asset_id="m1", job_id=job_id, beat_id=1, media_type=MediaType.PHOTO,
            file_path=str(img1), source_provider="wikimedia", headline="Race action",
            caption_text="Verstappen takes pole.", start_ms=0, end_ms=400, duration_seconds=0.4,
        ),
        MediaAsset(
            asset_id="m2", job_id=job_id, beat_id=2, media_type=MediaType.GRAPHIC,
            file_path=str(cta_img), source_provider="pil_cta_card", headline="Like & Subscribe CTA",
            caption_text="Hit like and subscribe for daily F1 shorts!", start_ms=400, end_ms=1400, duration_seconds=1.0,
        ),
    ])

    render_dir = tmp_path / "renders" / job_id
    _make_silent_wav(render_dir / "voice.wav", duration_sec=1.4)
    _make_ass_file(render_dir / f"captions_{job_id}.ass")

    stage = RenderPipelineStage(db_manager, renders_dir=str(tmp_path / "renders"))
    result = await stage.render_video_for_job(
        job_id=job_id,
        fps=15,
        burn_subtitles=True,
        ken_burns=False,
        preset="ultrafast",
    )

    out_file = Path(result.video_path)
    assert out_file.exists()
    assert result.file_size_bytes > 2000
    assert result.segments_count == 2
    assert result.segments[1].effect == "cta_animate"
    assert result.segments[1].frames_dir is None
    assert not (render_dir / "cta_frames").exists()

    # Extract two frames inside CTA window (t=0.5s vs t=1.25s) to prove animated pixels change in the final MP4
    ffmpeg = resolve_ffmpeg_exe()
    f_early = tmp_path / "cta_early.png"
    f_late = tmp_path / "cta_late.png"
    subprocess.run([ffmpeg, "-y", "-ss", "0.50", "-i", str(out_file), "-frames:v", "1", str(f_early)], check=True, capture_output=True)
    subprocess.run([ffmpeg, "-y", "-ss", "1.25", "-i", str(out_file), "-frames:v", "1", str(f_late)], check=True, capture_output=True)
    with Image.open(f_early) as im1, Image.open(f_late) as im2:
        assert ImageChops.difference(im1, im2).getbbox() is not None

"""Milestone 9 FFmpeg Video Compositor & Checkpoint 3 Approval Stage.

Assembles grounded 1080x1920 beat visuals (with subtle Ken Burns motion),
synthesized commentary audio (voice.mp3/wav), and word-level highlighted ASS
subtitles into an H.264/AAC MP4 vertical short.
"""
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Tuple

from app.logging_config import get_logger
from pipeline.caption_generator import CaptionGenerator
from pipeline.db import DatabaseManager
from pipeline.media.card_generator import MediaCardGenerator
from pipeline.media_stage import MediaPipelineStage
from pipeline.sport_detector import resolve_effective_sport
from pipeline.state_machine import PipelineStateMachine
from pipeline.voice_generator import DEFAULT_SPORTS_VOICE, VoiceGenerator
from schemas.common import JobStatus, StageName
from schemas.config import is_serverless_env
from schemas.media import MediaAsset, MediaType
from schemas.render import RenderResult, RenderSegment
from schemas.voice import VoiceStageResult

logger = get_logger(__name__)

ELIGIBLE_RENDER_STATUSES = {
    JobStatus.MEDIA_READY,
    JobStatus.RENDERED,
    JobStatus.VIDEO_APPROVED,
    JobStatus.PUBLISHED,
}

ALLOWED_X264_PRESETS = {
    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"
}


def resolve_ffmpeg_exe() -> str:
    """Locate an FFmpeg executable from PATH or bundled imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled
    except Exception as e:
        logger.debug("imageio-ffmpeg lookup failed: %s", str(e))

    raise RuntimeError(
        "FFmpeg executable not found on PATH or via imageio-ffmpeg. "
        "Install ffmpeg or imageio-ffmpeg to enable video rendering."
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape filesystem path for safe inclusion in an FFmpeg filter argument."""
    resolved = str(path.resolve()).replace("\\", "/")
    return (
        resolved
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace(",", "\\,")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


class RenderPipelineStage:
    """Orchestrates Milestone 9 MP4 assembly and Checkpoint 3 video approval."""

    def __init__(
        self,
        db: DatabaseManager,
        state_machine: Optional[PipelineStateMachine] = None,
        renders_dir: str = "data/renders",
        ffmpeg_exe: Optional[str] = None,
        card_generator: Optional[MediaCardGenerator] = None,
        assets_dir: Optional[str] = None,
    ):
        self.db = db
        self.state_machine = state_machine or PipelineStateMachine(db)
        self.renders_dir = Path(renders_dir)
        self.assets_dir = Path(assets_dir) if assets_dir else self.renders_dir.parent / "assets"
        self._ffmpeg_exe = ffmpeg_exe
        self.card_generator = card_generator or MediaCardGenerator()

    def _get_ffmpeg(self) -> str:
        if not self._ffmpeg_exe:
            self._ffmpeg_exe = resolve_ffmpeg_exe()
        return self._ffmpeg_exe

    def _resolve_audio_and_ass(self, job_id: str) -> Tuple[Path, Optional[Path], float]:
        """Locate voiceover audio, optional ASS caption file, and target audio duration."""
        job_render_dir = self.renders_dir / job_id
        audio_path: Optional[Path] = None
        ass_path: Optional[Path] = None
        voice_duration = 0.0

        for candidate in (job_render_dir / "voice.mp3", job_render_dir / "voice.wav"):
            if candidate.exists():
                audio_path = candidate
                break

        candidate_ass = job_render_dir / f"captions_{job_id}.ass"
        if candidate_ass.exists():
            ass_path = candidate_ass

        latest_voice = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)
        if latest_voice and latest_voice.status == "COMPLETED":
            try:
                vdata = json.loads(latest_voice.output_json)
                voice_duration = float(vdata.get("total_duration_seconds") or 0.0)
                if not audio_path:
                    recorded_audio = vdata.get("audio", {}).get("audio_path")
                    if recorded_audio and Path(recorded_audio).exists():
                        audio_path = Path(recorded_audio)
                if not ass_path:
                    recorded_ass = vdata.get("subtitles", {}).get("ass_path")
                    if recorded_ass and Path(recorded_ass).exists():
                        ass_path = Path(recorded_ass)
            except Exception as e:
                logger.debug("Could not parse voice stage metadata for job %s: %s", job_id, str(e))

        if not audio_path or not audio_path.exists():
            raise ValueError(f"Synthesized voice audio not found for job {job_id}. Generate voiceover first.")

        return audio_path, ass_path, voice_duration

    def _build_segments(
        self,
        assets: List[MediaAsset],
        voice_duration: float,
        motion_profile: str = "subtle_drift",
    ) -> Tuple[List[RenderSegment], float]:
        """Build ordered beat visual segments and ensure total visual span covers the voice track."""
        sorted_assets = sorted(assets, key=lambda a: a.beat_id)
        segments: List[RenderSegment] = []

        for idx, asset in enumerate(sorted_assets):
            img_path = Path(asset.file_path)
            if not img_path.exists():
                raise ValueError(f"Media image file missing for beat {asset.beat_id}: {asset.file_path}")

            dur = max(0.25, (asset.end_ms - asset.start_ms) / 1000.0 if asset.end_ms > asset.start_ms else asset.duration_seconds)
            if asset.media_type == MediaType.GRAPHIC or asset.source_provider == "pil_cta_card":
                effect = "cta_animate"
            elif asset.source_provider == "first_party_chart" or asset.media_type == MediaType.STAT_CARD:
                effect = "static_hud" if motion_profile == "static_hud" else (
                    "vertical_pan" if motion_profile == "vertical_pan" and idx % 2 == 1 else "subtle_zoom"
                )
            elif motion_profile == "vertical_pan":
                effect = "vertical_pan" if idx % 2 == 0 else "zoom_out"
            elif motion_profile == "clean_cut":
                effect = "static_hud"
            else:
                effect = "zoom_in" if idx % 2 == 0 else "zoom_out"

            segments.append(
                RenderSegment(
                    beat_id=asset.beat_id,
                    image_path=str(img_path),
                    start_ms=asset.start_ms,
                    end_ms=asset.end_ms,
                    duration_seconds=round(dur, 3),
                    effect=effect,
                )
            )

        total_dur = round(sum(s.duration_seconds for s in segments), 3)
        if voice_duration > total_dur and segments:
            # Extend final segment slightly so video covers the full commentary track
            delta = round(voice_duration - total_dur + 0.05, 3)
            segments[-1].duration_seconds = round(segments[-1].duration_seconds + delta, 3)
            total_dur = round(sum(s.duration_seconds for s in segments), 3)

        target_duration = round(max(voice_duration, total_dur), 2)
        return segments, target_duration

    def build_ffmpeg_command(
        self,
        segments: List[RenderSegment],
        audio_path: Path,
        output_path: Path,
        ass_path: Optional[Path] = None,
        fps: int = 30,
        burn_subtitles: bool = True,
        ken_burns: bool = True,
        crf: int = 23,
        preset: str = "veryfast",
        cta_fps: Optional[int] = None,
    ) -> List[str]:
        """Construct the deterministic FFmpeg command to assemble the 1080x1920 MP4."""
        ffmpeg = self._get_ffmpeg()
        safe_preset = preset if preset in ALLOWED_X264_PRESETS else "veryfast"
        cta_input_fps = cta_fps or fps
        cmd: List[str] = [ffmpeg, "-y"]

        filter_chains: List[str] = []
        concat_inputs: List[str] = []

        for idx, seg in enumerate(segments):
            if seg.effect == "cta_animate" and seg.frames_dir:
                frame_pattern = str(Path(seg.frames_dir) / "frame_%04d.png")
                cmd.extend(["-framerate", str(cta_input_fps), "-i", frame_pattern])
                chain = (
                    f"[{idx}:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                    f"crop=1080:1920,setsar=1,fps={fps},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]"
                )
            elif ken_burns:
                frames = max(1, int(math.ceil(seg.duration_seconds * fps)))
                # Feed a single still frame to zoompan so d={frames} produces exact beat duration
                # (passing -loop 1 would multiply frames * duration and stall on Beat 1).
                cmd.extend(["-i", seg.image_path])
                if seg.effect == "zoom_out":
                    z_expr = f"max(1.06-0.06*(on/{frames}),1.0)"
                    x_expr = "iw/2-(iw/zoom/2)"
                    y_expr = "ih/2-(ih/zoom/2)"
                elif seg.effect == "vertical_pan":
                    z_expr = "1.06"
                    x_expr = "iw/2-(iw/zoom/2)"
                    y_expr = f"(ih-ih/zoom)*min(1.0,on/{frames})"
                elif seg.effect == "static_hud":
                    z_expr = "1.0"
                    x_expr = "iw/2-(iw/zoom/2)"
                    y_expr = "ih/2-(ih/zoom/2)"
                elif seg.effect in ("subtle_zoom", "cta_animate"):
                    z_expr = f"min(1.0+0.03*(on/{frames}),1.03)"
                    x_expr = "iw/2-(iw/zoom/2)"
                    y_expr = "ih/2-(ih/zoom/2)"
                else:
                    z_expr = f"min(1.0+0.06*(on/{frames}),1.06)"
                    x_expr = "iw/2-(iw/zoom/2)"
                    y_expr = "ih/2-(ih/zoom/2)"

                # 1280x2276 (>1080x1920 by >1.18x) keeps zoom sharp while cutting Lambda RAM ~40%
                chain = (
                    f"[{idx}:v]scale=1280:2276:force_original_aspect_ratio=increase,"
                    f"crop=1280:2276,setsar=1,"
                    f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':"
                    f"d={frames}:s=1080x1920:fps={fps},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]"
                )
            else:
                cmd.extend(["-loop", "1", "-t", f"{seg.duration_seconds:.3f}", "-i", seg.image_path])
                chain = (
                    f"[{idx}:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                    f"crop=1080:1920,setsar=1,fps={fps},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]"
                )
            filter_chains.append(chain)
            concat_inputs.append(f"[v{idx}]")

        audio_input_idx = len(segments)
        cmd.extend(["-i", str(audio_path)])

        concat_str = "".join(concat_inputs)
        if burn_subtitles and ass_path and ass_path.exists():
            escaped_ass = _escape_ffmpeg_filter_path(ass_path)
            filter_chains.append(f"{concat_str}concat=n={len(segments)}:v=1:a=0[vcat]")
            filter_chains.append(f"[vcat]ass='{escaped_ass}'[vout]")
        else:
            filter_chains.append(f"{concat_str}concat=n={len(segments)}:v=1:a=0[vout]")

        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_chains),
                "-map",
                "[vout]",
                "-map",
                f"{audio_input_idx}:a:0",
                "-c:v",
                "libx264",
                "-preset",
                safe_preset,
                "-threads",
                "2",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_path),
            ]
        )
        return cmd

    def _run_ffmpeg_sync(self, cmd: List[str]) -> None:
        """Execute FFmpeg synchronously inside worker thread."""
        logger.info("Executing FFmpeg render (%d args) -> %s", len(cmd), cmd[-1])
        timeout = 45 if is_serverless_env() else None
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "FFmpeg render timed out under serverless time limits. Disable Ken Burns or use shorter beats."
            ) from exc
        if proc.returncode != 0:
            stderr_tail = "\n".join(proc.stderr.splitlines()[-15:]) if proc.stderr else "unknown error"
            raise RuntimeError(f"FFmpeg render failed (exit {proc.returncode}): {stderr_tail}")

    async def _recover_serverless_inputs_if_missing(self, job_id: str, assets: List[MediaAsset]) -> None:
        """Recover /tmp audio, captions, or beat images on a fresh serverless container before rendering."""
        job_render_dir = self.renders_dir / job_id
        job_render_dir.mkdir(parents=True, exist_ok=True)

        has_audio = any((job_render_dir / f).exists() for f in ("voice.mp3", "voice.wav"))
        ass_candidate = job_render_dir / f"captions_{job_id}.ass"
        latest_voice = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)

        if latest_voice and latest_voice.status == "COMPLETED":
            try:
                v_res = VoiceStageResult(**json.loads(latest_voice.output_json))
                if not ass_candidate.exists() and v_res.subtitles.words:
                    CaptionGenerator().write_subtitles(
                        words=v_res.subtitles.words,
                        output_dir=job_render_dir,
                        job_id=job_id,
                        beats=v_res.beat_timings,
                    )
                if not has_audio:
                    script = self.db.get_script_for_job(job_id)
                    if script and script.beats:
                        full_text = " ".join(b.spoken_text.strip() for b in script.beats if b.spoken_text.strip())
                        if full_text:
                            vg = VoiceGenerator(voice=v_res.audio.voice_used or DEFAULT_SPORTS_VOICE)
                            await vg.synthesize(full_text, job_render_dir / "voice.mp3", job_id)
            except Exception as e:
                logger.warning("Could not recover voice/captions on container for job %s: %s", job_id, str(e))

        missing_assets = [a for a in assets if not Path(a.file_path).exists()]
        if missing_assets:
            media_stage = MediaPipelineStage(db=self.db, state_machine=self.state_machine, assets_dir=str(self.assets_dir))
            updated = False
            for asset in missing_assets:
                recovered = await media_stage.ensure_beat_image_on_disk(job_id, asset)
                if recovered:
                    asset.file_path = str(recovered)
                    updated = True
            if updated:
                self.db.save_media_assets(assets)

    async def render_video_for_job(
        self,
        job_id: str,
        fps: int = 30,
        burn_subtitles: bool = True,
        ken_burns: bool = True,
        crf: int = 23,
        preset: str = "veryfast",
    ) -> RenderResult:
        """Assemble final 1080x1920 vertical MP4 short and transition job to RENDERED."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        if job.status not in ELIGIBLE_RENDER_STATUSES:
            raise ValueError(
                f"Job {job_id} must be in MEDIA_READY status before rendering (current: {job.status.value})"
            )

        assets = self.db.get_media_assets_for_job(job_id)
        if not assets:
            raise ValueError(f"No media assets found for job {job_id}. Ground media assets first.")

        if is_serverless_env():
            await self._recover_serverless_inputs_if_missing(job_id, assets)

        audio_path, ass_path, voice_duration = self._resolve_audio_and_ass(job_id)
        motion_profile = "subtle_drift"
        fmt_run = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.FORMAT_ROUTE)
        if fmt_run and fmt_run.status == "COMPLETED":
            try:
                motion_profile = json.loads(fmt_run.output_json or "{}").get("motion_profile") or "subtle_drift"
            except Exception:
                motion_profile = "subtle_drift"
        segments, duration_seconds = self._build_segments(assets, voice_duration, motion_profile=motion_profile)

        job_render_dir = self.renders_dir / job_id
        job_render_dir.mkdir(parents=True, exist_ok=True)
        output_path = job_render_dir / f"short_{job_id}.mp4"

        cta_frames_root = job_render_dir / "cta_frames"
        subtitles_burned = bool(burn_subtitles and ass_path and ass_path.exists())
        serverless = is_serverless_env()
        cta_fps = min(fps, 12) if serverless else fps
        effective_preset = "ultrafast" if (serverless and preset == "veryfast") else preset

        cta_segments = [s for s in segments if s.effect == "cta_animate"]
        try:
            if cta_segments:
                script = self.db.get_script_for_job(job_id)
                cta_headline = script.headline if script else "Thanks for watching!"
                assets_by_beat = {a.beat_id: a for a in assets}
                texts = [cta_headline] + [a.caption_text or "" for a in assets]
                try:
                    sources = self.db.get_sources_for_job(job_id) or []
                    urls = [s.url for s in sources if getattr(s, "url", None)]
                except Exception:
                    urls = []
                effective_sport = resolve_effective_sport(
                    fallback_sport=job.sport, urls=urls, texts=texts
                )

                for seg in cta_segments:
                    beat_dir = cta_frames_root / f"beat_{seg.beat_id}"
                    asset = assets_by_beat.get(seg.beat_id)
                    spoken = (asset.caption_text if asset and asset.caption_text else None) or (
                        "Enjoyed this update? Hit like and subscribe for daily sports shorts!"
                    )
                    await asyncio.to_thread(
                        self.card_generator.generate_cta_animation_frames,
                        cta_headline,
                        spoken,
                        effective_sport,
                        beat_dir,
                        seg.duration_seconds,
                        cta_fps,
                    )
                    seg.frames_dir = str(beat_dir)

            cmd = self.build_ffmpeg_command(
                segments=segments,
                audio_path=audio_path,
                output_path=output_path,
                ass_path=ass_path,
                fps=fps,
                burn_subtitles=subtitles_burned,
                ken_burns=ken_burns,
                crf=crf,
                preset=effective_preset,
                cta_fps=cta_fps,
            )

            await asyncio.to_thread(self._run_ffmpeg_sync, cmd)
        finally:
            if cta_frames_root.exists():
                shutil.rmtree(cta_frames_root, ignore_errors=True)
            for seg in cta_segments:
                seg.frames_dir = None

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Rendered video file was not created or is empty: {output_path}")

        file_size_bytes = output_path.stat().st_size
        result = RenderResult(
            job_id=job_id,
            video_path=str(output_path),
            audio_path=str(audio_path),
            ass_path=str(ass_path) if ass_path else None,
            duration_seconds=duration_seconds,
            file_size_bytes=file_size_bytes,
            width=1080,
            height=1920,
            fps=fps,
            subtitles_burned=subtitles_burned,
            ken_burns=ken_burns,
            segments_count=len(segments),
            segments=segments,
            is_approved=False,
        )

        self.state_machine.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.RENDER,
            input_data={
                "segments_count": len(segments),
                "fps": fps,
                "burn_subtitles": subtitles_burned,
                "ken_burns": ken_burns,
                "crf": crf,
                "preset": preset,
            },
            output_data=result.model_dump(mode="json"),
            success=True,
            allow_rerun=True,
        )

        logger.info(
            "Video rendered for job %s: %s (%.2fs, %d bytes, subtitles_burned=%s)",
            job_id,
            output_path,
            duration_seconds,
            file_size_bytes,
            subtitles_burned,
        )
        return result

    def get_render_result(self, job_id: str) -> Optional[RenderResult]:
        """Retrieve latest completed RenderResult for a job, if any."""
        latest_render = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.RENDER)
        if not latest_render or latest_render.status != "COMPLETED":
            return None
        data = json.loads(latest_render.output_json)
        return RenderResult(**data)

    def approve_video_checkpoint(self, job_id: str) -> RenderResult:
        """Checkpoint 3: Human approves rendered video, transitioning status to VIDEO_APPROVED."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        if job.status not in (JobStatus.RENDERED, JobStatus.VIDEO_APPROVED):
            raise ValueError(
                f"Job {job_id} must be in RENDERED status to approve video (current: {job.status.value})"
            )

        render_result = self.get_render_result(job_id)
        if not render_result or not Path(render_result.video_path).exists():
            raise ValueError(f"Rendered video not found on disk for job {job_id}")

        approved_at = datetime.now(timezone.utc).isoformat()
        render_result.is_approved = True
        render_result.approved_at = approved_at

        self.db.record_stage_run(
            job_id=job_id,
            stage_name=StageName.RENDER,
            input_data={"action": "approve_video"},
            output_data=render_result.model_dump(mode="json"),
            status="COMPLETED",
        )
        self.state_machine.transition_job(job_id, JobStatus.VIDEO_APPROVED, allow_rerun=True)
        logger.info("Checkpoint 3 completed: Job %s video approved", job_id)
        return render_result

"""FastAPI endpoints for Voice Synthesis, Word-Level Timestamps, and Subtitle Captions."""
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.logging_config import get_logger
from pipeline.caption_generator import CaptionGenerator
from pipeline.db import DatabaseManager
from pipeline.state_machine import PipelineStateMachine
from pipeline.voice_generator import DEFAULT_SPORTS_VOICE, VoiceGenerator
from pipeline.voice_stage import VoicePipelineStage
from schemas.common import StageName
from schemas.config import RootConfig, is_serverless_env
from schemas.voice import AudioMetadata, SubtitleChunk, SubtitleFileRecord, VoiceStageResult

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["Voice & Captions"])

AVAILABLE_VOICES = [
    {
        "id": "en-GB-RyanNeural",
        "name": "Ryan (UK - Commentator)",
        "gender": "Male",
        "locale": "en-GB",
        "description": "Crisp, authoritative British broadcast commentary. Recommended for Football & F1.",
    },
    {
        "id": "en-GB-ThomasNeural",
        "name": "Thomas (UK - Energetic)",
        "gender": "Male",
        "locale": "en-GB",
        "description": "Fast-paced, energetic commentary style.",
    },
    {
        "id": "en-US-ChristopherNeural",
        "name": "Christopher (US - Confident)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Deep, confident American broadcast narrator.",
    },
    {
        "id": "en-US-GuyNeural",
        "name": "Guy (US - Broadcast)",
        "gender": "Male",
        "locale": "en-US",
        "description": "Dynamic, conversational American sports anchor.",
    },
    {
        "id": "en-AU-WilliamNeural",
        "name": "William (AU - Cricket)",
        "gender": "Male",
        "locale": "en-AU",
        "description": "Australian sports commentary voice, excellent for Cricket.",
    },
    {
        "id": "en-GB-SoniaNeural",
        "name": "Sonia (UK - Studio Anchor)",
        "gender": "Female",
        "locale": "en-GB",
        "description": "Engaging, clear British studio anchor voice.",
    },
]


class GenerateVoiceRequest(BaseModel):
    voice_override: Optional[str] = Field(
        default=None,
        description="Optional voice ID override (e.g. en-GB-RyanNeural)",
    )


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_state_machine(request: Request) -> PipelineStateMachine:
    return request.app.state.state_machine


def get_config(request: Request) -> RootConfig:
    return request.app.state.config


@router.get("/voices", response_model=List[Dict[str, str]])
async def list_available_voices() -> List[Dict[str, str]]:
    """List curated sports commentary voices available for synthesis."""
    return AVAILABLE_VOICES


def _attach_inline_audio(result: VoiceStageResult, include_inline: bool = False) -> None:
    """Attach base64 audio data URL in serverless/inline mode so playback survives container hops."""
    if not (include_inline or is_serverless_env()):
        return
    audio_path = Path(result.audio.audio_path)
    if not audio_path.exists():
        return
    try:
        raw = audio_path.read_bytes()
        if len(raw) <= 2_500_000:
            mime = "audio/wav" if audio_path.suffix.lower() == ".wav" else "audio/mpeg"
            result.audio_data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    except Exception as e:
        logger.debug("Failed to encode inline audio for %s: %s", result.job_id, str(e))


@router.post("/jobs/{job_id}/generate-voice", response_model=VoiceStageResult)
async def generate_voice(
    job_id: str,
    payload: Optional[GenerateVoiceRequest] = None,
    inline: bool = Query(False, description="Include base64 audio data URL in response"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> VoiceStageResult:
    """Generate audio voiceover track and synchronized ASS/SRT captions for approved script."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    voice_override = payload.voice_override if payload else None
    auto_cfg = cfg.autonomous
    vg = VoiceGenerator(
        voice=voice_override or "en-GB-RyanNeural",
        strict_commercial=bool(auto_cfg.enabled and auto_cfg.commercial_mode),
        allow_noncommercial_tts=bool(auto_cfg.allow_noncommercial_tts),
        allow_offline_fallback=not bool(auto_cfg.enabled),
        backend=auto_cfg.tts_backend,
    )
    stage = VoicePipelineStage(
        db=db,
        voice_generator=vg,
        state_machine=sm,
        renders_dir=cfg.app.renders_dir,
    )

    try:
        result = await stage.process_voice_and_captions(
            job_id=job_id,
            voice_override=voice_override,
        )
        _attach_inline_audio(result, include_inline=inline)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Voice generation failed for job %s: %s", job_id, str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Voice generation failed: {str(e)}")


@router.get("/jobs/{job_id}/voice", response_model=VoiceStageResult)
async def get_voice_info(
    job_id: str,
    inline: bool = Query(False, description="Include base64 audio data URL in response"),
    db: DatabaseManager = Depends(get_db),
) -> VoiceStageResult:
    """Get metadata for synthesized voiceover and caption files."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    latest_run = db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)
    if not latest_run or latest_run.status != "COMPLETED":
        raise HTTPException(status_code=404, detail="Voice has not been generated for this job yet")

    try:
        data = json.loads(latest_run.output_json)
        res = VoiceStageResult(**data)
        _attach_inline_audio(res, include_inline=inline)
        return res
    except Exception as e:
        logger.error("Failed to parse voice stage run for job %s: %s", job_id, str(e))
        raise HTTPException(status_code=500, detail="Invalid voice stage run record")


@router.get("/jobs/{job_id}/audio")
async def get_audio_file(
    job_id: str,
    db: DatabaseManager = Depends(get_db),
    cfg: RootConfig = Depends(get_config),
) -> FileResponse:
    """Stream or download the generated voiceover MP3 audio."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    # Check renders directory
    renders_dir = Path(cfg.app.renders_dir) / job_id
    audio_path = renders_dir / "voice.mp3"
    media_type = "audio/mpeg"

    if not audio_path.exists():
        wav_path = renders_dir / "voice.wav"
        if wav_path.exists():
            audio_path = wav_path
            media_type = "audio/wav"
        elif is_serverless_env():
            latest_run = db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)
            script = db.get_script_for_job(job_id)
            if latest_run and latest_run.status == "COMPLETED" and script and script.beats:
                try:
                    vdata = VoiceStageResult(**json.loads(latest_run.output_json))
                    full_text = " ".join(b.spoken_text.strip() for b in script.beats if b.spoken_text.strip())
                    if full_text:
                        meta, _ = await VoiceGenerator(
                            voice=vdata.audio.voice_used or DEFAULT_SPORTS_VOICE
                        ).synthesize(full_text, audio_path, job_id)
                        actual = Path(meta.audio_path)
                        if actual.exists():
                            audio_path = actual
                            media_type = "audio/wav" if actual.suffix.lower() == ".wav" else "audio/mpeg"
                except Exception as e:
                    logger.debug("On-demand audio recovery failed for job %s: %s", job_id, str(e))

    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found for this job")

    return FileResponse(
        path=str(audio_path),
        media_type=media_type,
        filename=audio_path.name,
    )


@router.get("/jobs/{job_id}/captions")
async def get_captions(
    job_id: str,
    format: str = Query("json", description="Output format: json, ass, or srt"),
    db: DatabaseManager = Depends(get_db),
    cfg: RootConfig = Depends(get_config),
) -> Any:
    """Retrieve captions in JSON chunk format, or download .ass / .srt file directly."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    renders_dir = Path(cfg.app.renders_dir) / job_id
    ass_path = renders_dir / f"captions_{job_id}.ass"
    srt_path = renders_dir / f"captions_{job_id}.srt"

    if format in ("ass", "srt"):
        target_path = ass_path if format == "ass" else srt_path
        if not target_path.exists():
            latest_run = db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)
            if latest_run and latest_run.status == "COMPLETED":
                try:
                    stage_result = VoiceStageResult(**json.loads(latest_run.output_json))
                    if stage_result.subtitles.words:
                        CaptionGenerator().write_subtitles(
                            words=stage_result.subtitles.words,
                            output_dir=renders_dir,
                            job_id=job_id,
                            beats=stage_result.beat_timings,
                        )
                except Exception as e:
                    logger.debug("Subtitle regeneration failed for job %s: %s", job_id, str(e))
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"{format.upper()} caption file not found")
        return FileResponse(
            path=str(target_path),
            media_type="text/plain; charset=utf-8",
            filename=target_path.name,
        )
    else:  # json
        latest_run = db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)
        if not latest_run or latest_run.status != "COMPLETED":
            raise HTTPException(status_code=404, detail="Captions have not been generated yet")
        try:
            data = json.loads(latest_run.output_json)
            stage_result = VoiceStageResult(**data)
            cg = CaptionGenerator()
            chunks = cg.chunk_words(stage_result.subtitles.words)
            return {
                "job_id": job_id,
                "ass_path": stage_result.subtitles.ass_path,
                "srt_path": stage_result.subtitles.srt_path,
                "word_count": stage_result.words_total,
                "chunk_count": len(chunks),
                "chunks": [c.model_dump() for c in chunks],
                "words": [w.model_dump() for w in stage_result.subtitles.words],
                "beats": [b.model_dump() for b in stage_result.beat_timings],
            }
        except Exception as e:
            logger.error("Failed to parse captions JSON for job %s: %s", job_id, str(e))
            raise HTTPException(status_code=500, detail="Failed to retrieve captions data")

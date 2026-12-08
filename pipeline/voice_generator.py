"""Voice generation with $0 commercial backends (Azure F0, Kokoro/Piper) + dev Edge-TTS."""
import asyncio
import html
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import List, Optional, Tuple

import edge_tts
import httpx

from app.logging_config import get_logger
from schemas.voice import AudioMetadata, WordTimestamp

logger = get_logger(__name__)

DEFAULT_SPORTS_VOICE = "en-GB-RyanNeural"  # Professional, authoritative sports commentator voice
DEFAULT_SAMPLE_RATE = 24000

ALLOWED_PIPER_COMMERCIAL_VOICES = {
    "en_US-amy-medium",
    "en_US-ryan-high",
    "en_US-ryan-medium",
    "en_GB-alan-medium",
    "en_GB-cori-high",
    "en_GB-northern_english_male-medium",
}


class VoiceSynthesisError(RuntimeError):
    """Raised when commercial/strict voice synthesis fails and fallback is disallowed."""


class VoiceGenerator:
    """Synthesizes broadcast audio from script text and extracts word-level timestamps."""

    def __init__(
        self,
        voice: str = DEFAULT_SPORTS_VOICE,
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        strict_commercial: bool = False,
        allow_noncommercial_tts: bool = True,
        allow_offline_fallback: bool = True,
        backend: str = "auto",  # "auto" | "azure_f0" | "kokoro" | "piper" | "edge_tts"
    ):
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self.pitch = pitch
        self.strict_commercial = strict_commercial
        self.allow_noncommercial_tts = allow_noncommercial_tts
        self.allow_offline_fallback = allow_offline_fallback
        self.backend = backend

    @staticmethod
    def _estimate_word_timestamps(text: str, total_duration_sec: Optional[float] = None) -> List[WordTimestamp]:
        """Compute clean alphanumeric-aligned word timestamps scaled to real audio duration."""
        words_raw = [w for w in text.split() if w.strip()]
        if not words_raw:
            return []
        weights = [max(2.0, float(len(re.sub(r"[^\w]", "", w))) + (3.0 if re.search(r"[.!?;,]$", w) else 0.0)) for w in words_raw]
        total_w = sum(weights) or float(len(words_raw))
        dur_ms = int((total_duration_sec or max(1.0, len(words_raw) / 2.5)) * 1000)

        out: List[WordTimestamp] = []
        cursor = 0
        for w, wt in zip(words_raw, weights):
            span = max(80, int(round((wt / total_w) * dur_ms)))
            end_ms = min(dur_ms, cursor + span) if total_duration_sec else cursor + span
            out.append(WordTimestamp(word=w, start_ms=cursor, end_ms=max(cursor + 60, end_ms)))
            cursor = out[-1].end_ms
        return out

    async def synthesize(
        self,
        text: str,
        output_path: Path,
        job_id: str,
    ) -> Tuple[AudioMetadata, List[WordTimestamp]]:
        """Synthesize voiceover with commercial-first routing and optional dev fallback."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_text = " ".join(text.split()).strip()

        azure_key = os.getenv("AZURE_SPEECH_KEY", "").strip()
        azure_region = os.getenv("AZURE_SPEECH_REGION", "").strip()
        piper_model = os.getenv("PIPER_MODEL_PATH", "").strip()

        # 1. Explicit or auto Azure AI Speech Free Tier F0 (500k chars/mo $0 + commercial terms)
        if self.backend in ("auto", "azure_f0") and azure_key and azure_region:
            try:
                return await asyncio.wait_for(
                    self._synthesize_azure_f0(clean_text, output_path, job_id, azure_key, azure_region),
                    timeout=20.0,
                )
            except Exception as e:
                logger.warning("Azure Speech F0 synthesis failed (%s)", str(e))
                if self.backend == "azure_f0":
                    raise VoiceSynthesisError(f"Azure Speech F0 synthesis failed: {e}") from e

        # 2. Local open-weight commercial TTS (Piper / Kokoro) when installed cleanly
        if self.backend in ("auto", "piper") and piper_model:
            try:
                return await self._synthesize_piper(clean_text, output_path, job_id, Path(piper_model))
            except Exception as e:
                logger.warning("Piper local TTS failed (%s)", str(e))
                if self.backend == "piper":
                    raise VoiceSynthesisError(f"Piper synthesis failed: {e}") from e

        # 3. Edge-TTS (non-commercial consumer service; blocked under strict_commercial unless explicitly allowed)
        if self.backend in ("auto", "edge_tts"):
            if self.strict_commercial and not self.allow_noncommercial_tts:
                raise VoiceSynthesisError(
                    "Strict commercial mode blocked non-commercial edge-tts and no Azure F0 or Piper voice is configured."
                )
            try:
                return await asyncio.wait_for(
                    self._synthesize_edge_tts(clean_text, output_path, job_id),
                    timeout=18.0,
                )
            except Exception as e:
                if self.strict_commercial or not self.allow_offline_fallback:
                    raise VoiceSynthesisError(f"Voice synthesis failed without fallback: {e}") from e
                logger.warning("edge-tts synthesis failed (%s). Triggering offline fallback...", str(e))
                return await self._synthesize_offline_fallback(clean_text, output_path, job_id)

        if self.strict_commercial or not self.allow_offline_fallback:
            raise VoiceSynthesisError(f"No valid commercial TTS backend available (backend={self.backend})")

        return await self._synthesize_offline_fallback(clean_text, output_path, job_id)

    async def _synthesize_azure_f0(
        self,
        text: str,
        output_path: Path,
        job_id: str,
        subscription_key: str,
        region: str,
    ) -> Tuple[AudioMetadata, List[WordTimestamp]]:
        """Synthesize using official Azure AI Speech REST endpoint ($0 F0 tier supports commercial output)."""
        endpoint = f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1"
        lang_match = re.match(r"^([a-z]{2}-[A-Z]{2})-", self.voice)
        xml_lang = lang_match.group(1) if lang_match else "en-GB"
        escaped_text = html.escape(text)
        ssml = (
            f"<speak version='1.0' xml:lang='{xml_lang}'>"
            f"<voice xml:lang='{xml_lang}' name='{html.escape(self.voice)}'>"
            f"<prosody rate='{html.escape(self.rate)}' pitch='{html.escape(self.pitch)}'>{escaped_text}</prosody>"
            f"</voice></speak>"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": subscription_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "audio-24khz-96kbitrate-mono-mp3",
            "User-Agent": "SportsContentStudio/1.0",
        }
        async with httpx.AsyncClient(timeout=18.0) as client:
            resp = await client.post(endpoint, content=ssml.encode("utf-8"), headers=headers)
            resp.raise_for_status()
            audio_bytes = resp.content

        if not audio_bytes:
            raise RuntimeError("Empty audio response from Azure Speech F0")

        output_path.write_bytes(audio_bytes)
        # Estimate MP3 duration from 96kbps CBR stream size cleanly
        est_duration = max(1.0, len(audio_bytes) / (96_000 / 8.0))
        words = self._estimate_word_timestamps(text, total_duration_sec=est_duration)
        metadata = AudioMetadata(
            audio_path=str(output_path),
            duration_seconds=round(est_duration, 2),
            voice_used=f"azure:{self.voice}",
            sample_rate=DEFAULT_SAMPLE_RATE,
            word_count=len(words),
            format="mp3",
        )
        logger.info("Synthesized voice via Azure AI Speech F0 for job %s (%.2fs)", job_id, est_duration)
        return metadata, words

    async def _synthesize_piper(
        self,
        text: str,
        output_path: Path,
        job_id: str,
        model_path: Path,
    ) -> Tuple[AudioMetadata, List[WordTimestamp]]:
        """Synthesize via local open-source Piper CLI using commercially cleared voice models."""
        voice_stem = model_path.stem.replace(".onnx", "")
        if self.strict_commercial and voice_stem not in ALLOWED_PIPER_COMMERCIAL_VOICES:
            raise VoiceSynthesisError(
                f"Piper voice '{voice_stem}' is not in ALLOWED_PIPER_COMMERCIAL_VOICES"
            )
        piper_bin = shutil.which("piper")
        if not piper_bin:
            raise RuntimeError("piper CLI executable not found on PATH")
        if not model_path.is_file():
            raise RuntimeError(f"Piper model file missing: {model_path}")

        wav_out = output_path.with_suffix(".wav")
        proc = await asyncio.to_thread(
            subprocess.run,
            [piper_bin, "--model", str(model_path), "--output_file", str(wav_out)],
            input=text.encode("utf-8"),
            capture_output=True,
            check=True,
        )
        _ = proc
        import wave
        with wave.open(str(wav_out), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate() or 22050
            dur = max(0.5, frames / float(sr))

        words = self._estimate_word_timestamps(text, total_duration_sec=dur)
        metadata = AudioMetadata(
            audio_path=str(wav_out),
            duration_seconds=round(dur, 2),
            voice_used=f"piper:{voice_stem}",
            sample_rate=sr,
            word_count=len(words),
            format="wav",
        )
        logger.info("Synthesized voice via local Piper for job %s (%.2fs)", job_id, dur)
        return metadata, words

    async def _synthesize_edge_tts(
        self,
        text: str,
        output_path: Path,
        job_id: str,
    ) -> Tuple[AudioMetadata, List[WordTimestamp]]:
        """Generate audio and word timestamps via Microsoft Edge TTS service."""
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.voice,
            rate=self.rate,
            volume=self.volume,
            pitch=self.pitch,
            boundary="WordBoundary",
        )

        words: List[WordTimestamp] = []
        audio_chunks: List[bytes] = []

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_chunks.append(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                # offset and duration are in 100-nanosecond units (10^-7 sec)
                # 1 ms = 10,000 * 100ns units
                start_ms = int(chunk["offset"] // 10_000)
                duration_ms = int(chunk["duration"] // 10_000)
                end_ms = start_ms + max(50, duration_ms)
                word_text = chunk["text"].strip()
                if word_text:
                    words.append(
                        WordTimestamp(
                            word=word_text,
                            start_ms=start_ms,
                            end_ms=end_ms,
                        )
                    )

        if not audio_chunks:
            raise RuntimeError("No audio data returned by edge-tts service")

        # Write audio file (MP3)
        with open(output_path, "wb") as f:
            for b in audio_chunks:
                f.write(b)

        # Calculate duration
        total_duration = words[-1].end_sec if words else 0.0
        # If words ended early or duration is 0, estimate from file size or word count
        if total_duration <= 0.0:
            total_duration = max(1.0, len(text.split()) / 2.5)

        logger.info(
            "Synthesized voice with edge-tts for job %s: %s (%.2fs, %d words, voice=%s)",
            job_id,
            output_path,
            total_duration,
            len(words),
            self.voice,
        )

        metadata = AudioMetadata(
            audio_path=str(output_path),
            duration_seconds=round(total_duration, 2),
            voice_used=self.voice,
            sample_rate=DEFAULT_SAMPLE_RATE,
            word_count=len(words),
            format="mp3",
        )

        return metadata, words

    async def _synthesize_offline_fallback(
        self,
        text: str,
        output_path: Path,
        job_id: str,
    ) -> Tuple[AudioMetadata, List[WordTimestamp]]:
        """Fallback synthesis when network/edge-tts is unreachable."""
        words_raw = text.split()
        words: List[WordTimestamp] = []

        # Rhythmic pacing: average speaking rate ~2.5 words/sec (400ms per word)
        current_ms = 100
        for w in words_raw:
            # Word duration scales with length
            base_dur = max(200, int(len(w) * 65))
            if re.search(r"[\.,!?;]$", w):
                base_dur += 200  # pause on punctuation
            end_ms = current_ms + base_dur
            words.append(
                WordTimestamp(
                    word=w,
                    start_ms=current_ms,
                    end_ms=end_ms,
                )
            )
            current_ms = end_ms + 40  # 40ms inter-word gap

        total_duration = words[-1].end_sec if words else 1.0

        # Try pyttsx3 offline synthesis if available
        success_pyttsx3 = False
        try:
            import pyttsx3
            engine = pyttsx3.init()
            # If output is mp3 or wav, save to path
            wav_fallback = output_path.with_suffix(".wav")
            engine.save_to_file(text, str(wav_fallback))
            engine.runAndWait()
            if wav_fallback.exists() and wav_fallback.stat().st_size > 0:
                output_path = wav_fallback
                success_pyttsx3 = True
        except Exception as e:
            logger.debug("pyttsx3 engine failed (%s); generating synthetic audio file", str(e))

        # If pyttsx3 failed, generate a clean placeholder wave
        if not success_pyttsx3:
            # Write a minimal valid RIFF WAV container with silence/tone
            import wave
            import struct
            with wave.open(str(output_path.with_suffix(".wav")), "w") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                num_frames = int(total_duration * 16000)
                silence_frames = struct.pack("<h", 0) * num_frames
                wav_file.writeframes(silence_frames)
            output_path = output_path.with_suffix(".wav")

        metadata = AudioMetadata(
            audio_path=str(output_path),
            duration_seconds=round(total_duration, 2),
            voice_used="offline-fallback",
            sample_rate=16000,
            word_count=len(words),
            format=output_path.suffix.lstrip("."),
        )

        logger.info(
            "Synthesized voice with offline fallback for job %s: %s (%.2fs, %d words)",
            job_id,
            output_path,
            total_duration,
            len(words),
        )

        return metadata, words

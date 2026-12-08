"""Integration & regression tests for serverless Vercel production resilience."""
import io
from pathlib import Path
import struct
import wave
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from schemas.common import CorroborationStatus, FactType, JobStatus, SourceTier, SportType, StageName
from schemas.config import AppConfig, BrandConfig, LLMConfig, PipelineConfig, RootConfig, load_config
from schemas.facts import ExtractedFact
from schemas.media import MediaAsset, MediaType
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.sources import StoredSource
from schemas.voice import AudioMetadata, BeatTimestamp, SubtitleFileRecord, VoiceStageResult, WordTimestamp


def _make_config(tmp_path: Path, tag: str) -> RootConfig:
    base = tmp_path / tag
    base.mkdir(parents=True, exist_ok=True)
    return RootConfig(
        app=AppConfig(
            name="Sports Content Studio",
            env="production",
            database_path=str(base / "sports_shorts.db"),
            cache_dir=str(base / "cache"),
            assets_dir=str(base / "assets"),
            renders_dir=str(base / "renders"),
            published_dir=str(base / "published"),
        ),
        brand=BrandConfig(),
        llm=LLMConfig(),
        pipeline=PipelineConfig(),
    )


def _seed_container_job(client: TestClient, cfg: RootConfig, job_id: str) -> None:
    db = client.app.state.db
    db.create_job(job_id=job_id, sport=SportType.FOOTBALL)
    db.update_job_status(job_id, JobStatus.SCRIPT_APPROVED)

    db.save_source(
        StoredSource(
            source_id=f"src_{job_id}",
            job_id=job_id,
            url="https://bbc.com/sport/football/match",
            domain="bbc.com",
            source_tier=SourceTier.TIER_1,
            cleaned_text="Spain extended their 43-game unbeaten streak after a dramatic win in Madrid.",
        )
    )
    db.save_facts(
        [
            ExtractedFact(
                fact_id=f"fact_{job_id}_1",
                job_id=job_id,
                claim="Spain reached a 43-game unbeaten streak.",
                fact_type=FactType.RECORD,
                normalized_entities=["Spain"],
                normalized_value="43",
                source_id=f"src_{job_id}",
                evidence_quote="Spain extended their 43-game unbeaten streak",
                source_tier=SourceTier.TIER_1,
                corroboration_status=CorroborationStatus.VERIFIED,
            )
        ]
    )
    script = GeneratedScript(
        script_id=f"scr_{job_id}",
        job_id=job_id,
        headline="Spain Hit 43 Unbeaten",
        beats=[
            ScriptBeat(
                beat_id=1,
                beat_type=BeatType.FACTUAL_BEAT,
                spoken_text="Spain reached a 43-game unbeaten streak in Madrid.",
                cited_fact_ids=[f"fact_{job_id}_1"],
                estimated_duration_seconds=3.0,
            ),
            ScriptBeat(
                beat_id=2,
                beat_type=BeatType.CTA,
                spoken_text="Like and subscribe for daily sports shorts.",
                is_factual=False,
                estimated_duration_seconds=2.0,
            ),
        ],
        total_words=16,
        estimated_duration_seconds=5.0,
        model_used="gemini-test",
        verifier_model_used="gemini-test",
        lint_passed=True,
        all_supported=True,
        is_approved=True,
    )
    db.save_script(script)

    # Seed voice WAV + ASS subtitles + completed VOICE stage
    render_dir = Path(cfg.app.renders_dir) / job_id
    render_dir.mkdir(parents=True, exist_ok=True)
    wav_path = render_dir / "voice.wav"
    frames = int(0.8 * 16000)
    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<" + "h" * frames, *([0] * frames)))

    words = [
        WordTimestamp(word="Spain", start_ms=0, end_ms=300, beat_id=1),
        WordTimestamp(word="unbeaten.", start_ms=300, end_ms=600, beat_id=1),
        WordTimestamp(word="Subscribe!", start_ms=600, end_ms=800, beat_id=2),
    ]
    beats = [
        BeatTimestamp(beat_id=1, start_ms=0, end_ms=600, spoken_text=script.beats[0].spoken_text, word_count=2),
        BeatTimestamp(beat_id=2, start_ms=600, end_ms=800, spoken_text=script.beats[1].spoken_text, word_count=1),
    ]
    voice_res = VoiceStageResult(
        job_id=job_id,
        audio=AudioMetadata(
            audio_path=str(wav_path),
            duration_seconds=0.8,
            voice_used="en-GB-RyanNeural",
            sample_rate=16000,
            word_count=3,
            format="wav",
        ),
        subtitles=SubtitleFileRecord(
            job_id=job_id,
            ass_path=str(render_dir / f"captions_{job_id}.ass"),
            srt_path=str(render_dir / f"captions_{job_id}.srt"),
            chunk_count=2,
            word_count=3,
            words=words,
            beats=beats,
        ),
        words_total=3,
        total_duration_seconds=0.8,
        beat_timings=beats,
    )
    db.record_stage_run(
        job_id=job_id,
        stage_name=StageName.VOICE,
        input_data={"voice": "en-GB-RyanNeural"},
        output_data=voice_res.model_dump(mode="json"),
        status="COMPLETED",
    )


def test_serverless_config_hardening(monkeypatch: pytest.MonkeyPatch):
    """Serverless mode caps LLM timeouts/retries and strips localhost Ollama fallback."""
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    cfg = load_config("config/config.yaml")

    assert cfg.llm.timeout_seconds <= 15.0
    assert cfg.llm.max_retries_per_provider == 1
    assert "ollama" not in cfg.llm.fallback_order
    assert cfg.pipeline.max_script_retries <= 2


def test_cross_container_snapshot_restore_and_media_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Job snapshot exported from Container A restores onto Container B and heals missing /tmp files."""
    cfg_a = _make_config(tmp_path, "container_a")
    cfg_b = _make_config(tmp_path, "container_b")
    app_a = create_app(cfg_a)
    app_b = create_app(cfg_b)
    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    job_id = "serverless-hop-01"
    _seed_container_job(client_a, cfg_a, job_id)

    # Generate media on Container A with network disabled (forces crisp PIL stat/CTA cards)
    with patch("pipeline.media.fetcher.MediaFetcher.search_and_download", return_value=None):
        m_res = client_a.post(f"/api/jobs/{job_id}/generate-media?inline=true")
        assert m_res.status_code == 200
        m_payload = m_res.json()
        assert m_payload["total_assets"] == 2
        assert m_payload["assets"][0]["thumbnail_data_url"].startswith("data:image/jpeg;base64,")

    # Export full job snapshot from Container A
    snap_res = client_a.get(f"/api/jobs/{job_id}/snapshot")
    assert snap_res.status_code == 200
    snapshot = snap_res.json()

    # Verify Container B does not know this job before restore
    assert client_b.get(f"/api/jobs/{job_id}").status_code == 404

    # Restore snapshot onto Container B (Container B has empty assets/renders /tmp dirs)
    restore_res = client_b.post("/api/jobs/restore", json=snapshot)
    assert restore_res.status_code == 200
    assert job_id in restore_res.json()["restored"]

    # Inline voice preview returns audio_data_url even when ?inline=true is requested on Container A
    v_res = client_a.get(f"/api/jobs/{job_id}/voice?inline=true")
    assert v_res.status_code == 200
    assert v_res.json()["audio_data_url"].startswith("data:audio/wav;base64,")

    # Container B regenerates ASS & SRT captions on-demand from restored DB state
    ass_res = client_b.get(f"/api/jobs/{job_id}/captions?format=ass")
    assert ass_res.status_code == 200
    assert "Dialogue:" in ass_res.text

    srt_res = client_b.get(f"/api/jobs/{job_id}/captions?format=srt")
    assert srt_res.status_code == 200
    assert "-->" in srt_res.text

    # Container B regenerates missing beat images on-demand on /image request
    img_res = client_b.get(f"/api/jobs/{job_id}/media/1/image")
    assert img_res.status_code == 200
    with Image.open(io.BytesIO(img_res.content)) as im:
        assert im.size == (1080, 1920)

    cta_res = client_b.get(f"/api/jobs/{job_id}/media/2/image")
    assert cta_res.status_code == 200
    with Image.open(io.BytesIO(cta_res.content)) as im:
        assert im.size == (1080, 1920)

    # Full end-to-end serverless recovery test for render + approve across containers
    monkeypatch.setenv("VERCEL", "1")
    with patch("pipeline.voice_generator.VoiceGenerator._synthesize_edge_tts", side_effect=RuntimeError("offline")):
        r_res = client_b.post(f"/api/jobs/{job_id}/render", json={"burn_subtitles": False, "ken_burns": False, "preset": "ultrafast"})
        assert r_res.status_code == 200
        assert Path(r_res.json()["video_path"]).exists()

    app_res = client_b.post(f"/api/jobs/{job_id}/approve-video")
    assert app_res.status_code == 200
    assert app_res.json()["is_approved"] is True


def test_conflict_resolution_restores_fact_and_validates_choice(tmp_path: Path):
    """Resolving a conflict validates chosen_fact_id and restores winning fact usability."""
    from schemas.facts import ConflictRecord

    cfg = _make_config(tmp_path, "conflict_test")
    app = create_app(cfg)
    client = TestClient(app)
    db = app.state.db

    job_id = "conf-fix-01"
    db.create_job(job_id=job_id, sport=SportType.FOOTBALL)
    db.save_source(
        StoredSource(
            source_id="src_c1",
            job_id=job_id,
            url="https://bbc.co.uk/sport/1",
            domain="bbc.co.uk",
            source_tier=SourceTier.TIER_2,
            cleaned_text="Arsenal beat Chelsea 3-1 at Emirates Stadium.",
        )
    )
    db.save_facts(
        [
            ExtractedFact(
                fact_id="f_win",
                job_id=job_id,
                claim="Arsenal won 3-1.",
                fact_type=FactType.SCORE,
                normalized_entities=["Arsenal"],
                normalized_value="3-1",
                source_id="src_c1",
                evidence_quote="Arsenal beat Chelsea 3-1",
                source_tier=SourceTier.TIER_2,
                corroboration_status=CorroborationStatus.CONFLICTED,
                is_conflicted=True,
            ),
            ExtractedFact(
                fact_id="f_lose",
                job_id=job_id,
                claim="Arsenal won 2-1.",
                fact_type=FactType.SCORE,
                normalized_entities=["Arsenal"],
                normalized_value="2-1",
                source_id="src_c1",
                evidence_quote="Arsenal beat Chelsea 3-1",
                source_tier=SourceTier.TIER_2,
                corroboration_status=CorroborationStatus.CONFLICTED,
                is_conflicted=True,
            ),
        ]
    )
    db.save_conflict(
        ConflictRecord(
            conflict_id="c_1",
            job_id=job_id,
            entity_or_topic="Arsenal",
            fact_ids=["f_win", "f_lose"],
            conflicting_values=["3-1", "2-1"],
            sources=["bbc.co.uk", "other.com"],
        )
    )

    bad = client.post(
        f"/api/jobs/{job_id}/resolve-conflict",
        json={"conflict_id": "c_1", "chosen_fact_id": "nonexistent_fact"},
    )
    assert bad.status_code == 400

    ok = client.post(
        f"/api/jobs/{job_id}/resolve-conflict",
        json={"conflict_id": "c_1", "chosen_fact_id": "f_win"},
    )
    assert ok.status_code == 200
    assert ok.json()["resolved"] is True

    restored_fact = db.get_fact("f_win")
    assert restored_fact is not None
    assert restored_fact.is_conflicted is False
    assert restored_fact.corroboration_status == CorroborationStatus.REPORTED


def test_cricinfo_sport_detection_and_beat_alignment_and_linter(tmp_path: Path):
    """Verify cricinfo URL/cricket DRS detection, hyphenated beat alignment, and month linting."""
    from pipeline.caption_generator import CaptionGenerator
    from pipeline.db import DatabaseManager
    from pipeline.media_stage import MediaPipelineStage
    from pipeline.script_linter import DeterministicScriptLinter
    from pipeline.sources_trust import SourceTrustManager
    from pipeline.sport_detector import infer_sport_from_signals
    from pipeline.voice_stage import VoicePipelineStage

    assert SourceTrustManager.normalize_domain("https://www.cricinfo.com/story/123") == "espncricinfo.com"
    assert infer_sport_from_signals(
        urls=["https://www.cricinfo.com/rss/content/story/123"],
        texts=["Women's Test between South Africa and India to have DRS"],
    ) == SportType.CRICKET

    beats = [
        ScriptBeat(beat_id=1, beat_type=BeatType.FACTUAL_BEAT, spoken_text="Spain ended a 43-game streak."),
        ScriptBeat(beat_id=2, beat_type=BeatType.CTA, spoken_text="Like and subscribe!", is_factual=False),
    ]
    tts_words = [
        WordTimestamp(word="Spain", start_ms=0, end_ms=200),
        WordTimestamp(word="ended", start_ms=200, end_ms=400),
        WordTimestamp(word="a", start_ms=400, end_ms=500),
        WordTimestamp(word="43", start_ms=500, end_ms=700),
        WordTimestamp(word="game", start_ms=700, end_ms=900),
        WordTimestamp(word="streak", start_ms=900, end_ms=1200),
        WordTimestamp(word="Like", start_ms=1300, end_ms=1500),
        WordTimestamp(word="and", start_ms=1500, end_ms=1650),
        WordTimestamp(word="subscribe", start_ms=1650, end_ms=1900),
    ]
    aligned, _ = VoicePipelineStage.align_words_to_beats(beats, tts_words)
    assert [w.beat_id for w in aligned[:6]] == [1, 1, 1, 1, 1, 1]
    assert [w.beat_id for w in aligned[6:]] == [2, 2, 2]

    ass_out = CaptionGenerator().generate_ass_content([WordTimestamp(word="test{1}", start_ms=0, end_ms=300, beat_id=1)])
    assert "TEST(1)" in ass_out

    linter = DeterministicScriptLinter()
    fact = ExtractedFact(
        fact_id="f1",
        job_id="j1",
        claim="Arsenal won 2-0 on 2026-12-08.",
        fact_type=FactType.DATE,
        normalized_entities=["Arsenal"],
        source_id="s1",
        evidence_quote="Arsenal won 2-0 on 2026-12-08.",
        source_tier=SourceTier.TIER_1,
        corroboration_status=CorroborationStatus.VERIFIED,
    )
    b = ScriptBeat(beat_id=1, beat_type=BeatType.FACTUAL_BEAT, spoken_text="Arsenal won in December.", cited_fact_ids=["f1"])
    assert linter.lint_beat(b, {"f1": fact}, {"Arsenal"}) == []

    db = DatabaseManager(tmp_path / "m.db")
    ms = MediaPipelineStage(db=db, assets_dir=str(tmp_path / "assets"))
    assert ms._is_person_name("Abu Dhabi") is False
    assert ms._is_person_name("Notts County") is False
    assert ms._is_person_name("Dani Carvajal") is True


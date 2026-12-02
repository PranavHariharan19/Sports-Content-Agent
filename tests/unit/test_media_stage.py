"""Unit tests for Media Pipeline Stage query refinement, entity detection, and visual replacement."""
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from pipeline.db import DatabaseManager
from pipeline.media_stage import MediaPipelineStage, STOP_WORDS
from schemas.common import FactType, JobStatus, SportType, StageName, SourceTier, CorroborationStatus
from schemas.facts import ExtractedFact
from schemas.script import BeatType, ScriptBeat, GeneratedScript
from schemas.media import MediaType
from schemas.sources import StoredSource


def test_clean_entity_strips_stop_words():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    assert stage._clean_entity("Did England") == "England"
    assert stage._clean_entity("In this UEFA") == "UEFA"
    assert stage._clean_entity("Tuchel's") == "Tuchel"
    assert stage._clean_entity("Spain's") == "Spain"
    assert stage._clean_entity("What an") is None
    assert stage._clean_entity("65") is None


def test_is_person_name_heuristics():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    assert stage._is_person_name("Roy Keane") is True
    assert stage._is_person_name("Thomas Tuchel") is True
    assert stage._is_person_name("Mikel Oyarzabal") is True
    assert stage._is_person_name("Ben White") is True
    # Non-person entities
    assert stage._is_person_name("Nations League") is False
    assert stage._is_person_name("First Half") is False
    assert stage._is_person_name("Red Card") is False
    assert stage._is_person_name("Wanda Metropolitano") is False


def make_fact(fact_id: str, claim: str, normalized_val: str, fact_type: FactType) -> ExtractedFact:
    return ExtractedFact(
        fact_id=fact_id,
        job_id="test_job",
        source_id="test_source",
        claim=claim,
        evidence_quote=claim,
        normalized_value=normalized_val,
        fact_type=fact_type,
        corroboration_status=CorroborationStatus.VERIFIED,
        source_tier=SourceTier.TIER_1,
        source_url="https://skysports.com/1",
        published_at="2026-11-16T22:00:00Z",
    )


def test_is_stat_beat_prefers_photos_for_named_people():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    beat = ScriptBeat(
        beat_id=3,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="Roy Keane called England's first half performance perfect, and goals from Ezri Konsa and Ben White followed in the first 12 minutes of the second half!",
        estimated_duration_seconds=7.5,
    )
    quote_fact = make_fact(
        "fact_1",
        "Roy Keane described England's first-half performance as perfect.",
        "perfect",
        FactType.QUOTE
    )
    # Even with fact, because Roy Keane and Ben White are named, it should NOT be classified as stat card
    assert stage._is_stat_beat(beat, [quote_fact]) is False


def test_is_stat_beat_rejects_minute_markers():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    beat = ScriptBeat(
        beat_id=4,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="Elliot Anderson got sent off after 65 minutes of intense play.",
        estimated_duration_seconds=6.0,
    )
    minute_fact = make_fact(
        "fact_2",
        "Elliot Anderson was sent off after 65 minutes.",
        "65",
        FactType.OTHER
    )
    assert stage._is_stat_beat(beat, [minute_fact]) is False


def test_is_stat_beat_accepts_genuine_records():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    beat = ScriptBeat(
        beat_id=4,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="The defeat finally ended Spain's incredible 43-game unbeaten run.",
        estimated_duration_seconds=6.0,
    )
    record_fact = make_fact(
        "fact_3",
        "Spain's 43-game unbeaten run was ended by the defeat.",
        "43",
        FactType.RECORD
    )
    assert stage._is_stat_beat(beat, [record_fact]) is True


def test_build_queries_prioritizes_athletes_and_sports_context():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    beat = ScriptBeat(
        beat_id=2,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="At the Wanda Metropolitano, Thomas Tuchel led England to a massive victory.",
        estimated_duration_seconds=6.0,
    )
    queries = stage._build_queries_for_beat(beat, [], SportType.FOOTBALL)
    assert "Thomas Tuchel football" in queries
    assert "Thomas Tuchel" in queries
    assert any("Wanda Metropolitano" in q for q in queries)
    assert any("England national football team" in q or "England football" in q for q in queries)
    # Ensure no bare question word queries like "Did England"
    assert "Did England" not in queries


def test_create_stat_card_formats_milestones_without_sentiment_words(tmp_path):
    mock_db = MagicMock(spec=DatabaseManager)
    stage = MediaPipelineStage(db=mock_db, assets_dir=str(tmp_path))
    beat = ScriptBeat(
        beat_id=4,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="The defeat ended Spain's 43-game unbeaten run.",
        estimated_duration_seconds=6.0,
    )
    record_fact = make_fact(
        "fact_3",
        "Spain's 43-game unbeaten run was ended by the defeat.",
        "43",
        FactType.RECORD
    )
    timing = {"start_ms": 10000, "end_ms": 16000, "duration_seconds": 6.0}
    out_file = tmp_path / "test_card.jpg"

    asset = stage._create_stat_card_asset(
        job_id="job_test",
        beat=beat,
        cited_facts=[record_fact],
        sport=SportType.FOOTBALL,
        timing=timing,
        output_path=out_file,
    )

    assert asset.media_type == MediaType.STAT_CARD
    assert "43" in asset.headline
    assert "PERFECT" not in asset.headline
    assert out_file.exists()


def test_effective_sport_overrides_mislabeled_job_sport():
    mock_db = MagicMock(spec=DatabaseManager)
    mock_db.get_sources_for_job.return_value = [
        StoredSource(
            source_id="src_1",
            job_id="job_cricket_in_fb",
            url="https://www.skysports.com/cricket/news/12040/13618609/nz-india-draw",
            domain="skysports.com",
            source_tier=SourceTier.TIER_2,
            cleaned_text="India and New Zealand drew the two-Test series after 13.4 overs.",
        )
    ]
    stage = MediaPipelineStage(db=mock_db)
    script = GeneratedScript(
        script_id="scr_1",
        job_id="job_cricket_in_fb",
        headline="India draw series in New Zealand as rain scuppers second Test finish",
        beats=[
            ScriptBeat(
                beat_id=1,
                beat_type=BeatType.FACTUAL_BEAT,
                spoken_text="Only thirteen point four overs were bowled on the final day.",
                estimated_duration_seconds=5.0,
            )
        ],
    )
    effective = stage._get_effective_sport("job_cricket_in_fb", SportType.FOOTBALL, script, [])
    assert effective == SportType.CRICKET


def test_country_and_club_not_misclassified_as_person():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    assert stage._is_person_name("New Zealand") is False
    assert stage._is_person_name("South Africa") is False
    assert stage._is_person_name("Real Madrid") is False
    assert stage._is_person_name("Manchester United") is False
    assert stage._is_person_name("Hagley Oval") is False
    # Initials + surname ARE valid people
    assert stage._is_person_name("KL Rahul") is True
    assert stage._is_person_name("Devdutt Padikkal") is True


def test_queries_avoid_split_names_and_filler_words():
    stage = MediaPipelineStage(MagicMock(spec=DatabaseManager))
    beat = ScriptBeat(
        beat_id=4,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="Overnight, India resumed at Hagley Oval with KL Rahul and Devdutt Padikkal batting well.",
        estimated_duration_seconds=8.0,
    )
    queries = stage._build_queries_for_beat(beat, [], SportType.CRICKET)

    assert "KL Rahul cricket" in queries
    assert "Devdutt Padikkal cricket" in queries
    assert any("Hagley Oval" in q for q in queries)
    assert any("India national cricket team" in q for q in queries)

    joined = " | ".join(queries).lower()
    for bad in ("overnight", "rahul national", "devdutt national", "padikkal national", "rain national"):
        assert bad not in joined


@pytest.mark.asyncio
async def test_wikimedia_entity_queries_precede_pexels_fallback(tmp_path: Path):
    mock_db = MagicMock(spec=DatabaseManager)
    mock_fetcher = MagicMock()
    calls = []

    async def fake_search(query, output_path, sport, prefer_provider=None, exclude_attributions=None):
        calls.append((query, prefer_provider))
        if query == "KL Rahul" and prefer_provider == "wikimedia":
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"img")
            return ("wikimedia", "Wikimedia Commons // KL Rahul.jpg")
        return None

    mock_fetcher.search_and_download = fake_search
    stage = MediaPipelineStage(db=mock_db, fetcher=mock_fetcher, assets_dir=str(tmp_path))

    beat = ScriptBeat(
        beat_id=4,
        beat_type=BeatType.FACTUAL_BEAT,
        spoken_text="KL Rahul batted calmly for India.",
        estimated_duration_seconds=5.0,
    )
    asset = await stage._fetch_or_fallback_photo(
        job_id="job_test",
        beat=beat,
        cited_facts=[],
        sport=SportType.CRICKET,
        timing={"start_ms": 0, "end_ms": 5000, "duration_seconds": 5.0},
        output_path=tmp_path / "b4.jpg",
    )

    assert asset.source_provider == "wikimedia"
    assert asset.attribution == "Wikimedia Commons // KL Rahul.jpg"
    assert calls[0] == ("KL Rahul cricket", "wikimedia")
    assert calls[1] == ("KL Rahul", "wikimedia")
    assert all(prov == "wikimedia" for _, prov in calls)


@pytest.mark.asyncio
async def test_cross_beat_deduplication_excludes_prior_attributions(tmp_path: Path):
    from schemas.common import JobStatus
    from schemas.job import JobRecord

    mock_db = MagicMock(spec=DatabaseManager)
    mock_db.get_job.return_value = JobRecord(job_id="j_dedup", sport=SportType.CRICKET, status=JobStatus.SCRIPT_APPROVED)
    mock_db.get_sources_for_job.return_value = []
    mock_db.get_facts_for_job.return_value = []
    mock_db.get_latest_stage_run.return_value = None
    mock_db.get_script_for_job.return_value = GeneratedScript(
        script_id="s_dedup",
        job_id="j_dedup",
        headline="India and New Zealand draw Test series",
        beats=[
            ScriptBeat(beat_id=1, beat_type=BeatType.HOOK, spoken_text="India and New Zealand share the series!"),
            ScriptBeat(beat_id=2, beat_type=BeatType.FACTUAL_BEAT, spoken_text="New Zealand and India drew the final Test."),
        ],
    )

    mock_fetcher = MagicMock()
    seen_exclusions = []

    async def fake_search(query, output_path, sport, prefer_provider=None, exclude_attributions=None):
        seen_exclusions.append(set(exclude_attributions or set()))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"img")
        if "Wikimedia Commons // India celebration.jpg" not in (exclude_attributions or set()):
            return ("wikimedia", "Wikimedia Commons // India celebration.jpg")
        return ("wikimedia", "Wikimedia Commons // New Zealand cricket.jpg")

    mock_fetcher.search_and_download = fake_search
    stage = MediaPipelineStage(db=mock_db, fetcher=mock_fetcher, assets_dir=str(tmp_path))

    res = await stage.process_media_for_job("j_dedup")
    assert res.assets[0].attribution == "Wikimedia Commons // India celebration.jpg"
    assert res.assets[1].attribution == "Wikimedia Commons // New Zealand cricket.jpg"
    assert "Wikimedia Commons // India celebration.jpg" in seen_exclusions[1]

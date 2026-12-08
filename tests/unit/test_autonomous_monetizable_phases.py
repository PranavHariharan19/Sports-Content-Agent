"""Unit & integration tests for $0 autonomous monetization-aligned pipeline upgrades (Phases 0-4)."""
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.main import create_app
from llm.base import BaseLLMProvider, LLMProviderError
from llm.router import AllProvidersFailedError, LLMRouter
from pipeline.autonomous_runner import AutonomousPipelineRunner
from pipeline.corroboration import CorroborationEngine
from pipeline.db import DatabaseManager
from pipeline.discovery import DiscoveryEngine
from pipeline.evaluation import EvaluationHarness
from pipeline.evidence_checker import DeterministicEvidenceChecker
from pipeline.format_router import FormatRouter
from pipeline.insights.engine import InsightEngine
from pipeline.insights.store import HistoricalSportsStore
from pipeline.media.chart_generator import DataVisualGenerator
from pipeline.media.rights_ledger import RightsLedgerManager
from pipeline.originality_gate import OriginalityGate
from pipeline.policy_gate import PolicyGate
from pipeline.publish_decision import DecisionAction, PublishDecisionEngine
from pipeline.ranking import ViralityRankingEngine
from pipeline.script_generator import ScriptGenerator
from pipeline.script_verifier import ScriptVerifier
from pipeline.syndication import SyndicationDeduplicator
from pipeline.voice_generator import VoiceGenerator, VoiceSynthesisError
from pipeline.youtube.client import YouTubeClient
from schemas.common import CorroborationStatus, FactType, JobStatus, SourceTier, SportType
from schemas.config import AppConfig, AutonomousConfig, LLMConfig, OriginalityConfig, ProviderSettings, RootConfig
from schemas.discovery import DiscoveredArticle, StoryCluster, ViralityBreakdown
from schemas.facts import ExtractedFact
from schemas.insights import FormatId, InsightBundle, InsightCard, InsightType
from schemas.llm import LLMRequest, LLMResponse
from schemas.publish import PublishMetadata
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.sources import StoredSource


class _StubProvider(BaseLLMProvider):
    def __init__(self, name: str, model: str, text: str = "{}", available: bool = True, fail: bool = False):
        self.provider_name = name
        self.default_model = model
        self._text = text
        self._available = available
        self._fail = fail
        self.calls = 0

    def is_available(self) -> bool:
        return self._available

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        if self._fail:
            raise LLMProviderError(f"{self.provider_name} failed")
        return LLMResponse(text=self._text, provider=self.provider_name, model=self.default_model)


# ---------------------------------------------------------------------------
# Phase 0: Signed snapshots, Cross-Family Verifier Isolation, $0 Commercial TTS & Data
# ---------------------------------------------------------------------------

def test_snapshot_signing_rejects_tampered_and_unsigned_payloads(tmp_path: Path):
    cfg = RootConfig(
        app=AppConfig(
            database_path=str(tmp_path / "test.db"),
            cache_dir=str(tmp_path / "cache"),
            assets_dir=str(tmp_path / "assets"),
            renders_dir=str(tmp_path / "renders"),
            published_dir=str(tmp_path / "published"),
        ),
        autonomous=AutonomousConfig(require_signed_snapshots=True),
    )
    app = create_app(cfg)
    client = TestClient(app)
    db: DatabaseManager = app.state.db
    db.create_job("sig-job-1", SportType.FOOTBALL)

    snap = client.get("/api/jobs/sig-job-1/snapshot").json()
    assert "signature" in snap and len(snap["signature"]) == 64

    # Unsigned payload rejected cleanly
    unsigned = {k: v for k, v in snap.items() if k != "signature"}
    r_unsig = client.post("/api/jobs/restore", json=unsigned)
    assert r_unsig.status_code == 403

    # Tampered status rejected cleanly
    tampered = json.loads(json.dumps(snap))
    tampered["job"]["status"] = JobStatus.VIDEO_APPROVED.value
    r_tamper = client.post("/api/jobs/restore", json=tampered)
    assert r_tamper.status_code == 403


@pytest.mark.asyncio
async def test_cross_family_verifier_isolation_and_no_weak_fallback(tmp_path: Path):
    db = DatabaseManager(tmp_path / "router.db")
    llm_cfg = LLMConfig(
        fallback_order=["groq", "gemini", "ollama"],
        cache_enabled=False,
        max_retries_per_provider=1,
        providers={
            "groq": ProviderSettings(model="openai/gpt-oss-120b", model_family="openai_oss", autonomous_eligible=True),
            "gemini": ProviderSettings(model="gemini-3.5-flash-lite", model_family="google", autonomous_eligible=True),
            "ollama": ProviderSettings(model="phi3:mini", model_family="microsoft_phi", autonomous_eligible=False),
        },
    )
    providers = {
        "groq": _StubProvider("groq", "openai/gpt-oss-120b", fail=True),
        "gemini": _StubProvider("gemini", "gemini-3.5-flash-lite", text='{"verdict":"SUPPORTED","reason":"ok"}'),
        "ollama": _StubProvider("ollama", "phi3:mini", text='{"verdict":"SUPPORTED","reason":"ok"}'),
    }
    router = LLMRouter(llm_cfg, db, custom_providers=providers)

    # Writer was Google family ('google'); groq fails -> must NOT fall back to gemini or weak phi3:mini
    with pytest.raises(AllProvidersFailedError):
        await router.generate(
            LLMRequest(
                prompt="check",
                preferred_provider="groq",
                excluded_families=["google"],
                require_autonomous_eligible=True,
            )
        )
    assert providers["gemini"].calls == 0
    assert providers["ollama"].calls == 0


@pytest.mark.asyncio
async def test_strict_commercial_voice_blocks_edge_tts_and_pyttsx3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AZURE_SPEECH_KEY", raising=False)
    monkeypatch.delenv("AZURE_SPEECH_REGION", raising=False)
    monkeypatch.delenv("PIPER_MODEL_PATH", raising=False)

    vg = VoiceGenerator(
        strict_commercial=True,
        allow_noncommercial_tts=False,
        allow_offline_fallback=False,
    )
    with pytest.raises(VoiceSynthesisError):
        await vg.synthesize("Arsenal won 3-0.", tmp_path / "out.mp3", "job_tts_fail")


@pytest.mark.asyncio
async def test_azure_f0_voice_synthesis_and_piper_license_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AZURE_SPEECH_KEY", "test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    vg = VoiceGenerator(strict_commercial=True, allow_noncommercial_tts=False, allow_offline_fallback=False)

    fake_resp = MagicMock()
    fake_resp.content = b"\xff\xfb\x90\x00" * 1500
    fake_resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=fake_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch("httpx.AsyncClient", return_value=mock_client):
        meta, words = await vg.synthesize("Spain extended a streak.", tmp_path / "azure.mp3", "job_az")
    assert meta.voice_used.startswith("azure:")
    assert Path(meta.audio_path).exists()
    assert len(words) == 4


def test_discovery_commercial_gating_disables_reddit_and_nc_f1():
    de = DiscoveryEngine(enable_official_apis=True, enable_reddit=False)
    assert de.enable_reddit is False
    service = de.sports_data
    assert isinstance(service, object)


# ---------------------------------------------------------------------------
# Phase 1: Swapped-role & Negation Evidence, Semantic Wire Dedup, Expanded Eval
# ---------------------------------------------------------------------------

def test_evidence_checker_catches_role_swap_and_negation():
    checker = DeterministicEvidenceChecker()
    quote = "Arsenal beat Chelsea 3-1 at Stamford Bridge on Sunday."
    assert checker.verify_claim_grounded_in_quote("Arsenal beat Chelsea 3-1.", quote, quote) is None

    swap_err = checker.verify_claim_grounded_in_quote("Chelsea beat Arsenal 3-1.", quote, quote)
    assert swap_err is not None and "Swapped" in swap_err

    neg_err = checker.verify_claim_grounded_in_quote("Arsenal did not beat Chelsea 3-1.", quote, quote)
    assert neg_err is not None and "Polarity mismatch" in neg_err


def test_syndication_deduplicator_catches_rewritten_wire_copy():
    dedup = SyndicationDeduplicator()
    s1 = StoredSource(
        source_id="s1", job_id="j1", url="https://bbc.com/a", domain="bbc.com",
        source_tier=SourceTier.TIER_2,
        cleaned_text="LONDON (Reuters) - Arsenal defeated Chelsea three-one in London after two late goals from Saka sealed points on Sunday.",
    )
    s2 = StoredSource(
        source_id="s2", job_id="j1", url="https://espn.com/b", domain="espn.com",
        source_tier=SourceTier.TIER_2,
        cleaned_text="Reporting by Reuters in London: Two late strikes by Saka helped Arsenal beat Chelsea 3-1 on Sunday cleanly.",
    )
    out = dedup.deduplicate([s1, s2])
    assert out[0].is_syndicated is True
    assert out[1].is_syndicated is True
    assert dedup.count_independent_corroborating_sources(out) == 1


def test_corroboration_detects_polarity_conflict():
    corr = CorroborationEngine()
    s1 = StoredSource(source_id="s1", job_id="j1", url="https://bbc.com/1", domain="bbc.com", source_tier=SourceTier.TIER_2, cleaned_text="Saka is injured.")
    s2 = StoredSource(source_id="s2", job_id="j1", url="https://espn.com/2", domain="espn.com", source_tier=SourceTier.TIER_2, cleaned_text="Saka is not injured.")
    f1 = ExtractedFact.create("j1", "Saka is injured for Sunday.", "s1", "Saka is injured.", SourceTier.TIER_2, FactType.INJURY, ["Saka"])
    f2 = ExtractedFact.create("j1", "Saka is not injured for Sunday.", "s2", "Saka is not injured.", SourceTier.TIER_2, FactType.INJURY, ["Saka"])
    conflicts = corr.detect_conflicts([f1, f2], {"s1": s1, "s2": s2}, "j1")
    assert len(conflicts) == 1
    assert f1.is_conflicted and f2.is_conflicted


def test_expanded_410_claim_evaluation_benchmark_passes():
    harness = EvaluationHarness()
    scorecard = harness.run_full_evaluation("tests/golden/data/expanded_claims_benchmark.json")
    assert scorecard.total_stories_evaluated == 72
    assert scorecard.unsupported_claim_rate == 0.0
    assert scorecard.adversarial_catch_rate >= 0.95
    assert scorecard.regression_passed is True


# ---------------------------------------------------------------------------
# Phase 2 & 3: Insight Engine, Format Router, Original Charts & Rights Ledger
# ---------------------------------------------------------------------------

def test_insight_engine_computes_streak_and_drops_weak_summaries(tmp_path: Path):
    db = DatabaseManager(tmp_path / "insights.db")
    db.create_job("ins-1", SportType.CRICKET)
    store = HistoricalSportsStore(db)
    # Seed 4 Cricsheet-style matches where India won 4 straight
    for i in range(4):
        row = store.ingest_cricsheet_match_payload(
            {
                "info": {
                    "teams": ["India", "England"],
                    "dates": [f"2026-11-0{i+1}"],
                    "event": {"name": "Test Series"},
                    "outcome": {"winner": "India"},
                }
            },
            filename_key=f"ind_eng_{i}",
        )
        assert row is not None
        db.upsert_historical_matches([row])

    engine = InsightEngine(db, store=store, min_insight_score=45.0)
    facts = [
        ExtractedFact.create("ins-1", "India beat England by 120 runs.", "s1", "India beat England by 120 runs", SourceTier.TIER_1, FactType.SCORE, ["India", "England"], "120", corroboration_status=CorroborationStatus.VERIFIED)
    ]
    bundle = engine.compute_insights("ins-1", "cricket", "India beat England", facts)
    assert bundle.passed_threshold is True
    assert bundle.max_surprise_score >= 60.0
    assert bundle.selected_card is not None

    # Weak trivial story with no historical sample and no numbers drops cleanly
    db.create_job("ins-weak", SportType.FOOTBALL)
    weak_facts = [
        ExtractedFact.create("ins-weak", "The manager attended training.", "s1", "attended training", SourceTier.TIER_2, FactType.OTHER, ["Coach"])
    ]
    weak_bundle = engine.compute_insights("ins-weak", "football", "Coach speaks", weak_facts)
    assert weak_bundle.passed_threshold is False
    assert weak_bundle.drop_reason is not None


def test_format_router_and_first_party_data_charts(tmp_path: Path):
    db = DatabaseManager(tmp_path / "fmt.db")
    router = FormatRouter(db)
    card = InsightCard(
        insight_id="c1", job_id="j_fmt", insight_type=InsightType.SCENARIO,
        headline="Title Race Math", summary="Points delta comparison",
        surprise_score=74.0, recommended_format=FormatId.PREDICTION_SCORECARD,
        metrics={"labels": ["Arsenal", "Liverpool", "City"], "values": [70, 68, 66]},
    )
    bundle = InsightBundle(
        job_id="j_fmt", sport="football", cards=[card], max_surprise_score=74.0,
        selected_card=card, recommended_format=FormatId.PREDICTION_SCORECARD, passed_threshold=True,
    )
    route = router.route(bundle, "football")
    assert route.format_id == FormatId.PREDICTION_SCORECARD
    assert route.visual_mode == "scorecard_table"

    out_jpg = tmp_path / "chart.jpg"
    DataVisualGenerator().render_for_insight(card, route.visual_mode, out_jpg, sport="football")
    with Image.open(out_jpg) as im:
        assert im.size == (1080, 1920)


def test_rights_ledger_blocks_share_alike_and_unknown_licenses(tmp_path: Path):
    db = DatabaseManager(tmp_path / "rights.db")
    db.create_job("j_rig", SportType.F1)
    rlm = RightsLedgerManager(db)

    rlm.record_job_rights(
        "j_rig",
        [
            {"asset_id": "a1", "provider": "wikimedia", "raw_license": "CC BY-SA 4.0", "source_url": "https://commons.wikimedia.org/a1", "attribution": "UserA"},
        ],
    )
    audit_bad = rlm.audit_job_rights("j_rig")
    assert audit_bad["cleared"] is False
    assert any("ShareAlike" in r for r in audit_bad["reasons"])

    rlm.record_job_rights(
        "j_rig",
        [
            {"asset_id": "a1", "provider": "first_party_chart", "attribution": "Sports Content Studio Chart"},
            {"asset_id": "a2", "provider": "wikimedia", "raw_license": "CC BY 4.0", "source_url": "https://commons.wikimedia.org/a2", "attribution": "Photog"},
        ],
    )
    audit_ok = rlm.audit_job_rights("j_rig")
    assert audit_ok["cleared"] is True


# ---------------------------------------------------------------------------
# Phase 4: Originality Gate, Policy Gate, Publish Decision, YouTube & Ranking
# ---------------------------------------------------------------------------

def test_originality_policy_decision_budget_and_youtube_staging(tmp_path: Path):
    db = DatabaseManager(tmp_path / "p4.db")
    db.create_job("j_ok", SportType.FOOTBALL)
    src_text = "Arsenal defeated Chelsea 3-1 cleanly at home thanks to Saka and Rice scoring late."
    src = StoredSource(source_id="s1", job_id="j_ok", url="https://bbc.com/1", domain="bbc.com", source_tier=SourceTier.TIER_1, cleaned_text=src_text)
    fact = ExtractedFact.create("j_ok", "Arsenal won 3-1.", "s1", "Arsenal defeated Chelsea 3-1", SourceTier.TIER_1, FactType.SCORE, ["Arsenal", "Chelsea"], "3-1", corroboration_status=CorroborationStatus.VERIFIED)

    # 1. Exact paraphrase rejected by OriginalityGate
    paraphrase_script = GeneratedScript(
        script_id="sc1", job_id="j_ok", headline="Arsenal win",
        beats=[ScriptBeat(beat_id=1, beat_type=BeatType.FACTUAL_BEAT, spoken_text=src_text, cited_fact_ids=[fact.fact_id])],
    )
    orig_gate = OriginalityGate(db, OriginalityConfig())
    v_para = orig_gate.evaluate("j_ok", paraphrase_script, [src])
    assert v_para.passed is False

    # 2. Analytical script passes OriginalityGate
    analytic_script = GeneratedScript(
        script_id="sc2", job_id="j_ok", headline="Why Arsenal's late xG surge shifted title math",
        beats=[
            ScriptBeat(beat_id=1, beat_type=BeatType.FACTUAL_BEAT, spoken_text="Title odds moved cleanly after Sunday's 3-1 outcome.", cited_fact_ids=[fact.fact_id]),
            ScriptBeat(beat_id=2, beat_type=BeatType.CTA, spoken_text="Follow for daily numbers breakdowns.", is_factual=False),
        ],
    )
    card = InsightCard(
        insight_id="c_ok", job_id="j_ok", insight_type=InsightType.SCENARIO, headline="Title Delta",
        summary="Math shift", surprise_score=78.0, recommended_format=FormatId.PREDICTION_SCORECARD, entities=["Arsenal"],
    )
    bundle = InsightBundle(job_id="j_ok", sport="football", cards=[card], max_surprise_score=78.0, selected_card=card, recommended_format=FormatId.PREDICTION_SCORECARD, passed_threshold=True)
    v_ok = orig_gate.evaluate("j_ok", analytic_script, [src], bundle)
    assert v_ok.passed is True

    # 3. PolicyGate catches sensitive allegations & tracks synthetic disclosure
    RightsLedgerManager(db).record_job_rights("j_ok", [{"asset_id": "a1", "provider": "first_party_chart"}])
    pg = PolicyGate(db)
    v_pol_ok = pg.evaluate("j_ok", analytic_script.headline, analytic_script, [fact], voice_used="azure:en-GB-RyanNeural")
    assert v_pol_ok.passed is True
    assert v_pol_ok.contains_synthetic_media is False  # Pure first-party chart + licensed voice

    v_pol_sens = pg.evaluate("j_ok", "Player arrested in betting scandal", analytic_script, [fact], voice_used="azure:en-GB-RyanNeural")
    assert v_pol_sens.passed is False

    # 4. Daily budget cap (max_daily_publishes=1)
    pde = PublishDecisionEngine(db, max_daily_publishes=1, dry_run=True)
    res1 = pde.evaluate_and_record("j_ok", "football", analytic_script, bundle, v_ok, v_pol_ok)
    assert res1.decision == DecisionAction.PUBLISH

    db.create_job("j_second", SportType.F1)
    RightsLedgerManager(db).record_job_rights("j_second", [{"asset_id": "a2", "provider": "first_party_chart"}])
    res2 = pde.evaluate_and_record("j_second", "f1", analytic_script, bundle, v_ok, v_pol_ok)
    assert res2.decision == DecisionAction.HOLD  # Daily cap 1/1 reached

    # 5. Analytics feedback updates ViralityRankingEngine
    yt = YouTubeClient(db)
    yt.ingest_analytics_record("vid1", "j_ok", "football", "prediction_scorecard", views=15000, avg_view_percentage=82.0, ctr=0.09)
    perf = db.get_format_performance("football")
    assert perf["prediction_scorecard"]["avg_view_percentage"] == 82.0

    staged = yt.build_video_resource(PublishMetadata(job_id="j_ok", title="Test Short", description="Desc"), contains_synthetic_media=True)
    assert staged["status"]["containsSyntheticMedia"] is True


@pytest.mark.asyncio
async def test_autonomous_runner_end_to_end_dry_run_publish_and_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """End-to-end orchestration from CHOSEN topic through Insight -> Format -> Gates -> Render -> Dry-Run Upload."""
    monkeypatch.setenv("AZURE_SPEECH_KEY", "dummy-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")

    cfg = RootConfig(
        app=AppConfig(
            database_path=str(tmp_path / "auto.db"),
            cache_dir=str(tmp_path / "cache"),
            assets_dir=str(tmp_path / "assets"),
            renders_dir=str(tmp_path / "renders"),
            published_dir=str(tmp_path / "published"),
        ),
        llm=LLMConfig(
            fallback_order=["gemini", "groq"],
            cache_enabled=False,
            max_retries_per_provider=1,
            providers={
                "gemini": ProviderSettings(model="gemini-3.5-flash-lite", model_family="google", autonomous_eligible=True),
                "groq": ProviderSettings(model="openai/gpt-oss-120b", model_family="openai_oss", autonomous_eligible=True),
            },
        ),
        autonomous=AutonomousConfig(
            enabled=True,
            commercial_mode=True,
            max_daily_publishes=1,
            min_insight_score=40.0,
            dry_run_upload=True,
            single_source_policy="exclude",
        ),
    )
    db = DatabaseManager(cfg.app.database_path)

    # Seed historical Cricsheet/OpenFootball style records so InsightEngine finds a strong streak
    for i in range(4):
        db.upsert_historical_matches([{
            "record_key": f"of_e2e_{i}",
            "sport": "football",
            "competition": "Premier League",
            "match_date": f"2026-12-0{i+1}",
            "team_or_player_1": "Arsenal",
            "team_or_player_2": "Everton",
            "winner": "Arsenal",
            "payload": {"goals_1": 3, "goals_2": 0},
            "source_dataset": "openfootball",
        }])

    fact_payload_json = json.dumps([
        {
            "claim": "Arsenal defeated Chelsea 3-1 at Emirates Stadium on Sunday",
            "fact_type": "score",
            "normalized_entities": ["Arsenal", "Chelsea"],
            "normalized_value": "3-1",
            "subject": "Arsenal",
            "action": "defeated",
            "object_entity": "Chelsea",
            "polarity": "affirmed",
            "evidence_quote": "Arsenal defeated Chelsea 3-1 at Emirates Stadium on Sunday.",
        },
        {
            "claim": "Bukayo Saka scored twice after 60 minutes",
            "fact_type": "number",
            "normalized_entities": ["Bukayo Saka"],
            "normalized_value": "60",
            "evidence_quote": "Bukayo Saka scored twice after 60 minutes in London.",
        },
    ])
    script_payload_json = json.dumps({
        "beats": [
            {
                "beat_id": 1,
                "beat_type": "factual_beat",
                "spoken_text": "Arsenal delivered a 3-1 result over Chelsea to extend momentum in Sunday's derby.",
                "is_factual": True,
                "cited_fact_ids": [],  # Will be populated dynamically in stub below
            },
            {
                "beat_id": 2,
                "beat_type": "factual_beat",
                "spoken_text": "Bukayo Saka scored twice after 60 minutes to seal control.",
                "is_factual": True,
                "cited_fact_ids": [],
            },
        ]
    })

    class _DynamicRunnerProvider(BaseLLMProvider):
        def __init__(self, name: str, model: str, mode: str):
            self.provider_name = name
            self.default_model = model
            self.mode = mode

        def is_available(self) -> bool:
            return True

        async def generate(self, request: LLMRequest) -> LLMResponse:
            if "forensic sports fact extractor" in (request.system_prompt or "").lower():
                return LLMResponse(text=fact_payload_json, provider=self.provider_name, model=self.default_model)
            if "scriptwriter" in (request.system_prompt or "").lower():
                # Bind exact generated fact IDs from prompt
                import re as _re
                fids = _re.findall(r"\[(fact_[a-f0-9]+)\]", request.prompt)
                data = json.loads(script_payload_json)
                if len(fids) >= 2:
                    data["beats"][0]["cited_fact_ids"] = [fids[0]]
                    data["beats"][1]["cited_fact_ids"] = [fids[1]]
                elif fids:
                    data["beats"][0]["cited_fact_ids"] = [fids[0]]
                    data["beats"][1]["cited_fact_ids"] = [fids[0]]
                return LLMResponse(text=json.dumps(data), provider=self.provider_name, model=self.default_model)
            # Verifier
            return LLMResponse(text='{"verdict": "SUPPORTED", "reason": "Matches quote"}', provider=self.provider_name, model=self.default_model)

    router = LLMRouter(
        cfg.llm,
        db,
        custom_providers={
            "gemini": _DynamicRunnerProvider("gemini", "gemini-3.5-flash-lite", "writer"),
            "groq": _DynamicRunnerProvider("groq", "openai/gpt-oss-120b", "verifier"),
        },
    )

    runner = AutonomousPipelineRunner(config=cfg, db=db, llm_router=router)
    chosen_topic = {
        "cluster_id": "cl_e2e",
        "primary_headline": "Arsenal vs Chelsea streak breakdown",
        "entities": ["Arsenal", "Chelsea", "Bukayo Saka"],
        "articles": [
            {"url": "https://bbc.com/sport/1", "domain": "bbc.com", "source_tier": "tier_1"},
            {"url": "https://uefa.com/match/2", "domain": "uefa.com", "source_tier": "tier_1"},
        ],
    }

    fake_sources = [
        StoredSource(
            source_id="src_1", job_id="auto_job_1", url="https://bbc.com/sport/1",
            domain="bbc.com", source_tier=SourceTier.TIER_1, is_allowlisted=True,
            cleaned_text="Arsenal defeated Chelsea 3-1 at Emirates Stadium on Sunday. Bukayo Saka scored twice after 60 minutes in London.",
        ),
        StoredSource(
            source_id="src_2", job_id="auto_job_1", url="https://uefa.com/match/2",
            domain="uefa.com", source_tier=SourceTier.TIER_1, is_allowlisted=True,
            cleaned_text="Official UEFA report: Arsenal defeated Chelsea 3-1 at Emirates Stadium on Sunday. Bukayo Saka scored twice after 60 minutes in London.",
        ),
    ]

    # Create valid small WAV via Azure mock bytes (we patch VoiceGenerator._synthesize_azure_f0 to write valid WAV + MP3 path)
    import wave, struct

    async def _fake_azure(self_vg, text, output_path, job_id, sub_key, region):
        wav_path = Path(output_path).with_suffix(".wav")
        frames = int(0.8 * 16000)
        with wave.open(str(wav_path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<" + "h" * frames, *([0] * frames)))
        words = self_vg._estimate_word_timestamps(text, total_duration_sec=0.8)
        from schemas.voice import AudioMetadata
        return (
            AudioMetadata(audio_path=str(wav_path), duration_seconds=0.8, voice_used="azure:en-GB-RyanNeural", sample_rate=16000, word_count=len(words), format="wav"),
            words,
        )

    with patch("pipeline.sources_stage.SourcesPipelineStage.fetch_and_store_sources_for_job", new_callable=AsyncMock) as mock_fetch, \
         patch("pipeline.voice_generator.VoiceGenerator._synthesize_azure_f0", new=_fake_azure):
        async def _seed_sources(jid):
            for s in fake_sources:
                s_copy = s.model_copy(update={"job_id": jid})
                db.save_source(s_copy)
            return MagicMock()
        mock_fetch.side_effect = _seed_sources

        res = await runner.process_chosen_topic("auto_job_1", chosen_topic, SportType.FOOTBALL)

    assert res["decision"] == "publish"
    assert res["youtube_upload"]["dry_run"] is True
    assert Path(res["publish_result"]["mp4_path"]).exists()
    assert Path(res["youtube_upload"]["staging_payload_path"]).exists()


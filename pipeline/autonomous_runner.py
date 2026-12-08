"""End-to-end zero-cost autonomous pipeline orchestrator aligned with YouTube policies."""
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from app.logging_config import get_logger
from llm.router import LLMRouter
from pipeline.clustering import StoryClusteringEngine
from pipeline.corroboration import CorroborationEngine
from pipeline.db import DatabaseManager
from pipeline.discovery import DiscoveryEngine
from pipeline.facts_extractor import FactsExtractor
from pipeline.facts_stage import FactsPipelineStage, InsufficientVerifiedFactsError
from pipeline.format_router import FormatRouter
from pipeline.insights.engine import InsightEngine
from pipeline.media.fetcher import MediaFetcher
from pipeline.media_stage import MediaPipelineStage
from pipeline.originality_gate import OriginalityGate
from pipeline.policy_gate import PolicyGate
from pipeline.publish_decision import DecisionAction, PublishDecisionEngine
from pipeline.publish_stage import PublishPipelineStage
from pipeline.ranking import ViralityRankingEngine
from pipeline.render_stage import RenderPipelineStage
from pipeline.script_generator import ScriptGenerator
from pipeline.script_linter import DeterministicScriptLinter
from pipeline.script_stage import ScriptPipelineStage
from pipeline.script_verifier import ScriptVerifier
from pipeline.sources_stage import SourcesPipelineStage
from pipeline.sources_trust import SourceTrustManager
from pipeline.sports_data import OfficialSportsDataService
from pipeline.state_machine import PipelineStateMachine
from pipeline.voice_generator import VoiceGenerator
from pipeline.voice_stage import VoicePipelineStage
from pipeline.youtube.client import YouTubeClient
from schemas.common import JobStatus, SportType, StageName
from schemas.config import RootConfig, load_config

logger = get_logger(__name__)


class AutonomousPipelineRunner:
    """Executes the full gated autonomous workflow for a single topic or discovered pool."""

    def __init__(self, config: Optional[RootConfig] = None, db: Optional[DatabaseManager] = None, llm_router: Optional[LLMRouter] = None):
        self.config = config or load_config()
        self.db = db or DatabaseManager(self.config.app.database_path)
        self.sm = PipelineStateMachine(self.db)
        self.router = llm_router or LLMRouter(self.config.llm, self.db)
        self.trust = SourceTrustManager()

        self.insight_engine = InsightEngine(self.db, min_insight_score=self.config.autonomous.min_insight_score)
        self.format_router = FormatRouter(self.db)
        self.originality_gate = OriginalityGate(self.db, self.config.originality)
        self.policy_gate = PolicyGate(self.db)
        self.decision_engine = PublishDecisionEngine(
            db=self.db,
            state_machine=self.sm,
            max_daily_publishes=self.config.autonomous.max_daily_publishes,
            dry_run=self.config.autonomous.dry_run_upload,
        )
        self.youtube_client = YouTubeClient(self.db)

    async def process_chosen_topic(
        self,
        job_id: str,
        chosen_topic: Dict[str, Any],
        sport: SportType,
    ) -> Dict[str, Any]:
        """Run Stages 3-10 autonomously with fail-closed gates and publish/hold/drop decision."""
        auto = self.config.autonomous
        job = self.db.get_job(job_id)
        if not job:
            self.db.create_job(job_id=job_id, sport=sport, status=JobStatus.RANKED)

        self.sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.RANKING,
            input_data={"autonomous": True},
            output_data={"chosen_topic": chosen_topic},
            success=True,
            allow_rerun=True,
        )
        self.sm.transition_job(job_id, JobStatus.TOPIC_CHOSEN, allow_rerun=True)

        # Stage 3: Sources (respecting commercial F1 flag)
        allow_nc_f1 = (not auto.commercial_mode) or auto.allow_noncommercial_f1
        src_stage = SourcesPipelineStage(
            db=self.db,
            state_machine=self.sm,
            trust_manager=self.trust,
            sports_data=OfficialSportsDataService(allow_noncommercial_f1=allow_nc_f1),
            enable_official_apis=True,
        )
        await src_stage.fetch_and_store_sources_for_job(job_id)

        # Stage 4: Facts + Corroboration
        facts_stage = FactsPipelineStage(
            db=self.db,
            llm_router=self.router,
            pipeline_config=self.config.pipeline,
            state_machine=self.sm,
        )
        try:
            ledger = await facts_stage.process_facts_for_job(job_id)
        except InsufficientVerifiedFactsError as exc:
            self.sm.transition_job(job_id, JobStatus.DROPPED, error_message=str(exc), allow_rerun=True)
            return {"job_id": job_id, "decision": DecisionAction.DROP.value, "reason": str(exc)}

        # Stage 4b: Insight Engine (must compute a meaningful non-summary finding)
        headline = str(chosen_topic.get("primary_headline") or "Sports Analysis")
        insight_bundle = self.insight_engine.compute_insights(
            job_id=job_id,
            sport=sport.value,
            headline=headline,
            facts=ledger.facts,
        )
        self.sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.INSIGHTS,
            input_data={"facts_count": len(ledger.facts)},
            output_data=insight_bundle.model_dump(mode="json"),
            success=insight_bundle.passed_threshold,
            allow_rerun=True,
        )
        if not insight_bundle.passed_threshold:
            self.sm.transition_job(job_id, JobStatus.DROPPED, error_message=insight_bundle.drop_reason, allow_rerun=True)
            return {"job_id": job_id, "decision": DecisionAction.DROP.value, "reason": insight_bundle.drop_reason}

        # Stage 4c: Format Router
        route_spec = self.format_router.route(insight_bundle, sport.value)
        self.sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.FORMAT_ROUTE,
            input_data={"max_surprise_score": insight_bundle.max_surprise_score},
            output_data=route_spec.model_dump(mode="json"),
            success=True,
            allow_rerun=True,
        )

        # Stage 5: Analytical Script + Cross-Family Verification + Single-Source Guard
        linter = DeterministicScriptLinter(
            enforce_outlet_attribution=(auto.single_source_policy == "require_spoken_attribution")
        )
        verifier = ScriptVerifier(
            llm_router=self.router,
            preferred_provider="groq",
            require_autonomous_eligible=not auto.allow_weak_llm_fallback,
        )
        generator = ScriptGenerator(self.router)
        script = await generator.generate_script(
            job_id=job_id,
            headline=headline,
            facts=ledger.facts,
            single_source_policy=auto.single_source_policy,
            format_id=route_spec.format_id.value,
            editorial_guidance=f"{route_spec.editorial_angle} {route_spec.guidance_prompt}".strip(),
        )
        facts_by_id = {f.fact_id: f for f in ledger.facts}
        ledger_ents = {e for f in ledger.facts for e in f.normalized_entities}
        script.beats = linter.lint_script(script.beats, facts_by_id, ledger_ents)
        excluded_fam = [script.writer_family] if (auto.enforce_cross_family_verifier and script.writer_family and script.writer_family != "mock") else []
        script.beats = await verifier.verify_script(script.beats, facts_by_id, excluded_families=excluded_fam)
        if verifier.last_model_used:
            script.verifier_model_used = verifier.last_model_used
        script.model_post_init(None)
        script.is_approved = bool(script.all_supported and script.lint_passed)
        self.db.save_script(script)
        self.sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.SCRIPT,
            input_data={"format_id": route_spec.format_id.value},
            output_data=script.model_dump(mode="json"),
            success=True,
            allow_rerun=True,
        )
        if not script.is_approved:
            self.sm.transition_job(job_id, JobStatus.HELD, error_message="Script failed autonomous lint/verification", allow_rerun=True)
            return {"job_id": job_id, "decision": DecisionAction.HOLD.value, "reason": "Script failed lint/verification"}
        self.sm.transition_job(job_id, JobStatus.SCRIPT_APPROVED, allow_rerun=True)

        # Stage 5b: Originality Gate
        sources = self.db.get_sources_for_job(job_id)
        orig_verdict = self.originality_gate.evaluate(job_id, script, sources, insight_bundle)
        if not orig_verdict.passed:
            dec = self.decision_engine.evaluate_and_record(
                job_id=job_id,
                sport=sport.value,
                script=script,
                insight_bundle=insight_bundle,
                originality=orig_verdict,
                policy=self.policy_gate.evaluate(job_id, headline, script, ledger.facts),
            )
            return dec.model_dump(mode="json")

        # Stage 6: Commercial Voice + Captions (no pyttsx3 fallback in autonomous mode)
        voice_gen = VoiceGenerator(
            strict_commercial=auto.commercial_mode,
            allow_noncommercial_tts=auto.allow_noncommercial_tts,
            allow_offline_fallback=False,
            backend=auto.tts_backend,
        )
        voice_stage = VoicePipelineStage(
            db=self.db,
            voice_generator=voice_gen,
            state_machine=self.sm,
            renders_dir=self.config.app.renders_dir,
        )
        voice_res = await voice_stage.process_voice_and_captions(job_id)

        # Stage 7: Data-First Visuals + Rights Ledger
        media_stage = MediaPipelineStage(
            db=self.db,
            fetcher=MediaFetcher(allow_share_alike=not auto.commercial_mode),
            state_machine=self.sm,
            assets_dir=self.config.app.assets_dir,
        )
        await media_stage.process_media_for_job(job_id, data_first=True)

        # Stage 8: FFmpeg Render with format motion profile
        render_stage = RenderPipelineStage(
            db=self.db,
            state_machine=self.sm,
            renders_dir=self.config.app.renders_dir,
            assets_dir=self.config.app.assets_dir,
        )
        render_res = await render_stage.render_video_for_job(job_id)

        # Stage 9: Policy Gate & Publish Decision (Publish / Hold / Drop)
        policy_verdict = self.policy_gate.evaluate(
            job_id=job_id,
            headline=headline,
            script=script,
            facts=ledger.facts,
            voice_used=voice_res.audio.voice_used,
        )
        decision_res = self.decision_engine.evaluate_and_record(
            job_id=job_id,
            sport=sport.value,
            script=script,
            insight_bundle=insight_bundle,
            originality=orig_verdict,
            policy=policy_verdict,
        )
        if decision_res.decision != DecisionAction.PUBLISH:
            return decision_res.model_dump(mode="json")

        # Stage 10: Grounded Export & YouTube Stage / Upload
        pub_stage = PublishPipelineStage(
            db=self.db,
            state_machine=self.sm,
            renders_dir=self.config.app.renders_dir,
            published_dir=self.config.app.published_dir,
        )
        pub_res = pub_stage.publish_job(job_id)
        upload_res = await self.youtube_client.upload_short(
            mp4_path=Path(pub_res.mp4_path),
            metadata=pub_res.metadata,
            contains_synthetic_media=policy_verdict.contains_synthetic_media,
            dry_run=auto.dry_run_upload,
        )
        return {
            "job_id": job_id,
            "decision": DecisionAction.PUBLISH.value,
            "format_id": route_spec.format_id.value,
            "contains_synthetic_media": policy_verdict.contains_synthetic_media,
            "publish_result": pub_res.model_dump(mode="json"),
            "youtube_upload": upload_res,
        }

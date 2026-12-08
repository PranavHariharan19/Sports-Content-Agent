import asyncio
import json
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.logging_config import get_logger
from pipeline.clustering import StoryClusteringEngine
from pipeline.db import DatabaseManager
from pipeline.discovery import DiscoveryEngine
from pipeline.ranking import ViralityRankingEngine
from pipeline.sources_trust import SourceTrustManager
from pipeline.sports_data import OfficialSportsDataService
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus, SportType, StageName
from schemas.config import RootConfig
from schemas.discovery import (
    AllSportsCandidateItem,
    AllSportsDiscoveryResult,
    ChooseTopicRequest,
    DiscoveryRunResult,
    StoryCluster,
)
from schemas.job import JobRecord

logger = get_logger(__name__)

router = APIRouter(prefix="/api/discovery", tags=["Discovery & Ranking"])


def get_db(request: Request) -> DatabaseManager:
    return request.app.state.db


def get_state_machine(request: Request) -> PipelineStateMachine:
    return request.app.state.state_machine


def get_config(request: Request) -> RootConfig:
    return request.app.state.config


async def _execute_discovery_for_sport(
    sport: SportType,
    job_id: Optional[str],
    include_llm_emotion: bool,
    db: DatabaseManager,
    sm: PipelineStateMachine,
    cfg: RootConfig,
) -> DiscoveryRunResult:
    """Shared helper to discover, cluster, score, and persist ranked candidates for one sport."""
    if job_id:
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    else:
        job = sm.create_new_job(sport=sport)
        job_id = job.job_id

    trust_manager = SourceTrustManager()
    auto_cfg = cfg.autonomous
    enable_reddit = True if not (auto_cfg.enabled and auto_cfg.commercial_mode) else auto_cfg.allow_reddit_discovery
    allow_nc_f1 = True if not (auto_cfg.enabled and auto_cfg.commercial_mode) else auto_cfg.allow_noncommercial_f1
    discovery_engine = DiscoveryEngine(
        trust_manager,
        sports_data=OfficialSportsDataService(allow_noncommercial_f1=allow_nc_f1),
        enable_official_apis=(cfg.app.env != "test"),
        enable_reddit=enable_reddit,
    )
    clustering_engine = StoryClusteringEngine(trust_manager)
    ranking_engine = ViralityRankingEngine(
        trust_manager=trust_manager,
        pipeline_config=cfg.pipeline,
        db=db,
    )

    try:
        articles = await discovery_engine.discover(sport, max_age_hours=cfg.pipeline.max_story_age_hours)
        clusters = clustering_engine.cluster_articles(articles, sport)
        top_candidates = await ranking_engine.score_and_rank_clusters(
            clusters=clusters,
            sport=sport,
            include_llm_emotion=include_llm_emotion,
        )

        discovery_input = {"sport": sport.value, "max_age_hours": cfg.pipeline.max_story_age_hours}
        discovery_output = {
            "articles_count": len(articles),
            "sources": list({a.domain for a in articles}),
        }
        sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.DISCOVERY,
            input_data=discovery_input,
            output_data=discovery_output,
            success=True,
            allow_rerun=True,
        )

        ranking_output = {
            "candidates_count": len(top_candidates),
            "candidates": [c.model_dump(mode="json") for c in top_candidates],
        }
        sm.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.RANKING,
            input_data={"clusters_count": len(clusters)},
            output_data=ranking_output,
            success=True,
            allow_rerun=True,
        )

        return DiscoveryRunResult(
            job_id=job_id,
            sport=sport,
            candidates=top_candidates,
            total_articles_discovered=len(articles),
            total_clusters_formed=len(clusters),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Discovery run failed for %s: %s", sport.value, str(e), exc_info=True)
        sm.transition_job(job_id=job_id, target_status=JobStatus.FAILED, error_message=str(e), allow_rerun=True)
        raise HTTPException(status_code=500, detail=f"Discovery failed: {str(e)}")


@router.post("/run", response_model=DiscoveryRunResult)
async def run_discovery(
    sport: SportType = Query(..., description="Sport category to discover"),
    job_id: Optional[str] = Query(None, description="Existing job ID or create new"),
    include_llm_emotion: bool = Query(False, description="Whether to include LLM emotion subscore"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> DiscoveryRunResult:
    """Run discovery, clustering, and deterministic ranking for a sport."""
    return await _execute_discovery_for_sport(
        sport=sport,
        job_id=job_id,
        include_llm_emotion=include_llm_emotion,
        db=db,
        sm=sm,
        cfg=cfg,
    )


@router.post("/run-all", response_model=AllSportsDiscoveryResult)
async def run_all_sports_discovery(
    include_llm_emotion: bool = Query(False, description="Whether to include LLM emotion subscore"),
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
    cfg: RootConfig = Depends(get_config),
) -> AllSportsDiscoveryResult:
    """Discover, cluster, and rank trending stories across Football, Cricket, and F1 together."""
    sports = [SportType.FOOTBALL, SportType.CRICKET, SportType.F1]
    tasks = [
        _execute_discovery_for_sport(
            sport=sp,
            job_id=None,
            include_llm_emotion=include_llm_emotion,
            db=db,
            sm=sm,
            cfg=cfg,
        )
        for sp in sports
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    jobs_by_sport: Dict[str, str] = {}
    counts_by_sport: Dict[str, int] = {sp.value: 0 for sp in sports}
    merged_candidates: List[AllSportsCandidateItem] = []
    total_articles = 0
    total_clusters = 0

    for sp, res in zip(sports, results):
        if isinstance(res, Exception):
            logger.warning("All-sports discovery skipped failed sport %s: %s", sp.value, str(res))
            continue
        jobs_by_sport[sp.value] = res.job_id
        counts_by_sport[sp.value] = len(res.candidates)
        total_articles += res.total_articles_discovered
        total_clusters += res.total_clusters_formed
        for c in res.candidates:
            item_data = c.model_dump()
            item_data["job_id"] = res.job_id
            merged_candidates.append(AllSportsCandidateItem(**item_data))

    if not jobs_by_sport:
        raise HTTPException(status_code=500, detail="All-sports discovery failed across every sport")

    merged_candidates.sort(key=lambda c: c.virality.final_score if c.virality else 0.0, reverse=True)
    return AllSportsDiscoveryResult(
        jobs_by_sport=jobs_by_sport,
        candidates=merged_candidates,
        counts_by_sport=counts_by_sport,
        total_articles_discovered=total_articles,
        total_clusters_formed=total_clusters,
    )


@router.get("/candidates", response_model=List[StoryCluster])
async def get_candidates(
    job_id: str = Query(..., description="Job ID to fetch ranked candidates for"),
    db: DatabaseManager = Depends(get_db),
) -> List[StoryCluster]:
    """Retrieve ranked story candidates from the latest ranking stage of a job."""
    stage_runs = db.get_stage_runs_for_job(job_id)
    for sr in reversed(stage_runs):
        if sr.stage_name == StageName.RANKING:
            output = sr.get_output()
            raw_candidates = output.get("candidates", [])
            if raw_candidates:
                return [StoryCluster.model_validate(c) for c in raw_candidates]

    raise HTTPException(status_code=404, detail="No ranking run found for this job")


@router.post("/choose-topic", response_model=JobRecord)
async def choose_topic(
    job_id: str = Query(..., description="Job ID"),
    fork: bool = Query(False, description="Spawn a new independent draft job leaving the source discovery pool untouched"),
    payload: ChooseTopicRequest = ...,
    db: DatabaseManager = Depends(get_db),
    sm: PipelineStateMachine = Depends(get_state_machine),
) -> JobRecord:
    """Human Checkpoint 1: Select a candidate topic to advance pipeline to TOPIC_CHOSEN."""
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if not fork and job.status not in (
        JobStatus.RANKED,
        JobStatus.TOPIC_CHOSEN,
        JobStatus.FACTS_VERIFIED,
        JobStatus.SCRIPT_DRAFTED,
        JobStatus.FAILED,
    ):
        raise HTTPException(
            status_code=400,
            detail=f"Job must be in a selectable status to choose topic (current: {job.status.value})",
        )

    target_cluster_id = payload.cluster_id.strip()

    # Find candidate clusters from all ranking stage runs
    stage_runs = db.get_stage_runs_for_job(job_id)
    candidates: List[Dict[str, Any]] = []
    already_chosen: Optional[Dict[str, Any]] = None
    discovery_run = None

    for sr in reversed(stage_runs):
        if sr.stage_name == StageName.DISCOVERY and discovery_run is None:
            discovery_run = sr
        if sr.stage_name == StageName.RANKING:
            out = sr.get_output()
            if not candidates and out.get("candidates"):
                candidates = out["candidates"]
            if not already_chosen and out.get("chosen_topic"):
                already_chosen = out["chosen_topic"]

    chosen = next((c for c in candidates if c.get("cluster_id") == target_cluster_id), None)
    if not chosen and already_chosen and already_chosen.get("cluster_id") == target_cluster_id:
        chosen = already_chosen

    if not chosen:
        raise HTTPException(status_code=404, detail=f"Candidate cluster {target_cluster_id} not found in job ranking")

    target_job_id = job_id
    if fork:
        new_job = sm.create_new_job(sport=job.sport)
        target_job_id = new_job.job_id
        if discovery_run:
            sm.record_stage_execution(
                job_id=target_job_id,
                stage_name=StageName.DISCOVERY,
                input_data=discovery_run.get_input(),
                output_data=discovery_run.get_output(),
                success=True,
                allow_rerun=True,
            )

    # Record checkpoint action, preserving candidates list for re-inspection and reruns
    output_data: Dict[str, Any] = {"chosen_topic": chosen}
    if candidates:
        output_data["candidates"] = candidates

    sm.record_stage_execution(
        job_id=target_job_id,
        stage_name=StageName.RANKING,  # updates with selection
        input_data={"action": "choose_topic", "cluster_id": target_cluster_id},
        output_data=output_data,
        success=True,
        allow_rerun=True,
    )

    # Advance state to TOPIC_CHOSEN
    updated_job = sm.transition_job(target_job_id, JobStatus.TOPIC_CHOSEN, allow_rerun=True)
    logger.info(
        "Human Checkpoint 1 completed: Job %s topic chosen '%s'%s",
        target_job_id,
        chosen.get("primary_headline"),
        f" (forked from {job_id})" if fork else "",
    )
    return updated_job

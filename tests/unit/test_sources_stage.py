import pytest
from pipeline.db import DatabaseManager
from pipeline.sources_stage import SourcesPipelineStage
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus, SportType, StageName


@pytest.mark.asyncio
async def test_sources_pipeline_stage_orchestration(db_manager: DatabaseManager, state_machine: PipelineStateMachine):
    """Verify SourcesPipelineStage stores sources, runs syndication, and records stage execution."""
    job = state_machine.create_new_job(SportType.FOOTBALL, job_id="stage-sources-job")
    state_machine.transition_job(job.job_id, JobStatus.RANKED)
    state_machine.transition_job(job.job_id, JobStatus.TOPIC_CHOSEN)

    stage = SourcesPipelineStage(db=db_manager, state_machine=state_machine)

    articles = [
        {
            "url": "https://www.bbc.co.uk/sport/football/story1",
            "title": "Arsenal win London derby",
            "published_at": "2026-11-16T12:00:00Z",
        },
        {
            "url": "https://www.skysports.com/football/story2",
            "title": "Arsenal defeat Chelsea 3-1",
            "published_at": "2026-11-16T12:15:00Z",
        },
    ]

    result = await stage.fetch_and_store_sources_for_job(
        job_id="stage-sources-job",
        article_overrides=articles,
    )

    assert result.total_sources == 2
    assert result.allowlisted_sources == 2
    assert len(result.sources) == 2

    # Check persistence in DB
    db_sources = db_manager.get_sources_for_job("stage-sources-job")
    assert len(db_sources) == 2
    assert db_sources[0].is_allowlisted is True

    # Check stage run recorded
    stage_run = db_manager.get_latest_stage_run("stage-sources-job", StageName.SOURCES)
    assert stage_run is not None
    assert stage_run.status == "COMPLETED"


@pytest.mark.asyncio
async def test_sources_rerun_replaces_stale_sources(db_manager: DatabaseManager, state_machine: PipelineStateMachine):
    """Verify re-running fetch_and_store_sources_for_job removes stale prior sources for that job."""
    from schemas.common import SourceTier
    from schemas.sources import StoredSource

    job = state_machine.create_new_job(SportType.F1, job_id="stage-sources-rerun")
    state_machine.transition_job(job.job_id, JobStatus.RANKED)
    state_machine.transition_job(job.job_id, JobStatus.TOPIC_CHOSEN)

    db_manager.save_source(
        StoredSource(
            source_id="src_stale_qatar",
            job_id=job.job_id,
            url="https://api.jolpi.ca/ergast/f1/2026/22/results.json",
            domain="api.jolpi.ca",
            source_tier=SourceTier.TIER_1,
            is_allowlisted=True,
            title="Official F1 Results: 2026 Qatar Grand Prix",
            cleaned_text="Old race results from Qatar.",
        )
    )

    stage = SourcesPipelineStage(db=db_manager, state_machine=state_machine, enable_official_apis=False)
    await stage.fetch_and_store_sources_for_job(
        job_id=job.job_id,
        article_overrides=[
            {
                "url": "https://www.bbc.co.uk/sport/formula1/abu-dhabi",
                "title": "Hadjar takes maiden F1 pole in Abu Dhabi",
                "published_at": "2026-12-06T11:00:00Z",
            }
        ],
    )

    remaining_ids = [s.source_id for s in db_manager.get_sources_for_job(job.job_id)]
    assert "src_stale_qatar" not in remaining_ids
    assert len(remaining_ids) == 1

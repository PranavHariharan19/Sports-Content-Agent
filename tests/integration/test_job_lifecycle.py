from fastapi.testclient import TestClient
from pipeline.db import DatabaseManager
from schemas.common import JobStatus, SportType, StageName


def test_health_check(test_client: TestClient):
    """Verify /health endpoint returns healthy status."""
    res = test_client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"


def test_job_api_lifecycle(test_client: TestClient, db_manager: DatabaseManager):
    """Verify job listing, detail retrieval, and stage tracking via API."""
    # Create a job in DB
    job = db_manager.create_job(job_id="api-job-123", sport=SportType.FOOTBALL)
    assert job.status == JobStatus.DISCOVERED

    # Record discovery stage run
    db_manager.record_stage_run(
        job_id="api-job-123",
        stage_name=StageName.DISCOVERY,
        input_data={"sources": ["bbc", "sky"]},
        output_data={"articles_found": 15},
    )

    # API: List jobs
    list_res = test_client.get("/api/jobs")
    assert list_res.status_code == 200
    jobs_data = list_res.json()
    assert len(jobs_data) >= 1
    assert any(j["job_id"] == "api-job-123" for j in jobs_data)

    # API: Get job detail
    detail_res = test_client.get("/api/jobs/api-job-123")
    assert detail_res.status_code == 200
    assert detail_res.json()["job_id"] == "api-job-123"
    assert detail_res.json()["sport"] == "football"

    # API: Get job stages
    stages_res = test_client.get("/api/jobs/api-job-123/stages")
    assert stages_res.status_code == 200
    stages_data = stages_res.json()
    assert len(stages_data) == 1
    assert stages_data[0]["stage_name"] == "discovery"
    assert stages_data[0]["status"] == "COMPLETED"

    # API: 404 for nonexistent job
    not_found = test_client.get("/api/jobs/nonexistent-id")
    assert not_found.status_code == 404


def test_dashboard_ui_renders_clean_controls(test_client: TestClient, db_manager: DatabaseManager):
    """Verify the SPA dashboard serves valid UI controls without CSS/DOM conflicts."""
    for route in ("/", "/ui"):
        res = test_client.get(route)
        assert res.status_code == 200
        html = res.text
        assert '<dialog id="mediaModal" closedby="any"' in html
        assert '<dialog id="overrideDialog" closedby="any"' in html
        assert '<dialog id="confirmDialog" closedby="any"' in html
        assert 'id="toastRegion"' in html
        assert 'data-page="discover"' in html
        assert 'data-page="script"' in html
        assert 'data-page="studio"' in html
        assert 'data-page="export"' in html
        assert 'data-page="research"' not in html
        assert "#0B1020" in html
        assert "#A3E635" in html
        assert "relative z-10 absolute" not in html
        assert "function navigateTo(" in html
        assert "function resetWorkflowSections()" in html
        assert "function escapeHtml(" in html
        assert "async function readErrorMessage(" in html


def test_record_beat_override_ignores_whitespace_edit(db_manager: DatabaseManager):
    """Verify whitespace-only edited text does not blank out a beat's spoken text."""
    from schemas.script import BeatType, GeneratedScript, ScriptBeat

    db_manager.create_job(job_id="ws-job-1", sport=SportType.FOOTBALL)
    script = GeneratedScript(
        script_id="scr_ws_1",
        job_id="ws-job-1",
        headline="Test Headline",
        beats=[
            ScriptBeat(
                beat_id=1,
                beat_type=BeatType.HOOK,
                spoken_text="Original commentary line.",
                is_factual=False,
            )
        ],
    )
    db_manager.save_script(script)

    updated = db_manager.record_beat_override(
        job_id="ws-job-1",
        beat_id=1,
        action="edit",
        reason="Reviewed whitespace case",
        edited_text="   ",
    )
    assert updated is not None
    assert updated.beats[0].spoken_text == "Original commentary line."
    assert updated.beats[0].word_count == 3

"""Integration tests for independent multi-draft creation, resuming, and discarding drafts."""
from datetime import datetime, timezone
import email.utils
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from pipeline.db import DatabaseManager
from schemas.common import JobStatus, StageName
from schemas.script import BeatType, GeneratedScript, ScriptBeat


def _multi_story_rss() -> str:
    now_rfc822 = email.utils.format_datetime(datetime.now(timezone.utc))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Cricket Feed</title>
    <item>
      <title>Virat Kohli scores 82nd international century in Perth Test</title>
      <link>https://www.espncricinfo.com/story/5001</link>
      <description>India take command in Perth.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
    <item>
      <title>Mitchell Starc claims six wickets against England at Gabba</title>
      <link>https://www.bbc.com/sport/cricket/5002</link>
      <description>Australia dominate with the pink ball.</description>
      <pubDate>{now_rfc822}</pubDate>
    </item>
  </channel>
</rss>
"""


def test_independent_drafts_fork_preserve_and_discard(test_client: TestClient, db_manager: DatabaseManager):
    """Creating a draft from discovery forks cleanly, preserves paused drafts, and discards drafts completely."""
    mock_resp = AsyncMock()
    mock_resp.status_code = 200
    mock_resp.text = _multi_story_rss()
    mock_resp.json = MagicMock(return_value={"items": []})

    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        run_res = test_client.post("/api/discovery/run?sport=cricket")
        assert run_res.status_code == 200
        run_data = run_res.json()

    pool_job_id = run_data["job_id"]
    candidates = run_data["candidates"]
    assert len(candidates) >= 2

    cluster_a = candidates[0]["cluster_id"]
    cluster_b = candidates[1]["cluster_id"]
    headline_a = candidates[0]["primary_headline"]
    headline_b = candidates[1]["primary_headline"]

    # 1. Start Draft A by forking from pool_job_id
    res_a = test_client.post(
        f"/api/discovery/choose-topic?job_id={pool_job_id}&fork=true",
        json={"cluster_id": cluster_a},
    )
    assert res_a.status_code == 200
    draft_a = res_a.json()
    draft_a_id = draft_a["job_id"]
    assert draft_a_id != pool_job_id
    assert draft_a["status"] == "TOPIC_CHOSEN"
    assert draft_a["headline"] == headline_a

    # Discovery pool stays RANKED and untouched
    pool_after_a = db_manager.get_job(pool_job_id)
    assert pool_after_a is not None
    assert pool_after_a.status == JobStatus.RANKED

    # Advance Draft A to SCRIPT_DRAFTED and create temporary asset/render files for discard test later
    script_a = GeneratedScript(
        script_id="scr_draft_a",
        job_id=draft_a_id,
        headline=headline_a,
        beats=[
            ScriptBeat(beat_id=1, beat_type=BeatType.HOOK, spoken_text="Historic cricket moment.", is_factual=False),
        ],
        total_words=3,
        estimated_duration_seconds=1.5,
        model_used="test-model",
        verifier_model_used="test-model",
    )
    db_manager.save_script(script_a)
    db_manager.update_job_status(draft_a_id, JobStatus.SCRIPT_DRAFTED)

    # 2. Switch back and start Draft B from the exact same discovery pool
    res_b = test_client.post(
        f"/api/discovery/choose-topic?job_id={pool_job_id}&fork=true",
        json={"cluster_id": cluster_b},
    )
    assert res_b.status_code == 200
    draft_b = res_b.json()
    draft_b_id = draft_b["job_id"]
    assert draft_b_id not in (pool_job_id, draft_a_id)
    assert draft_b["status"] == "TOPIC_CHOSEN"
    assert draft_b["headline"] == headline_b

    # Verify Draft A progress was NOT overwritten when Draft B started
    reloaded_a = test_client.get(f"/api/jobs/{draft_a_id}")
    assert reloaded_a.status_code == 200
    assert reloaded_a.json()["status"] == "SCRIPT_DRAFTED"
    assert test_client.get(f"/api/jobs/{draft_a_id}/script").status_code == 200

    # 3. drafts_only listing excludes RANKED pool jobs and surfaces both saved drafts with headlines
    drafts_res = test_client.get("/api/jobs?drafts_only=true")
    assert drafts_res.status_code == 200
    draft_ids = {j["job_id"]: j for j in drafts_res.json()}
    assert pool_job_id not in draft_ids
    assert draft_a_id in draft_ids
    assert draft_b_id in draft_ids
    assert draft_ids[draft_a_id]["headline"] == headline_a
    assert draft_ids[draft_b_id]["headline"] == headline_b

    # 4. Seed disk artifacts for Draft B and discard it via DELETE /api/jobs/{draft_b_id}
    cfg = test_client.app.state.config
    b_asset_dir = Path(cfg.app.assets_dir) / draft_b_id
    b_render_dir = Path(cfg.app.renders_dir) / draft_b_id
    b_asset_dir.mkdir(parents=True, exist_ok=True)
    b_render_dir.mkdir(parents=True, exist_ok=True)
    (b_asset_dir / "beat_1.jpg").write_bytes(b"img")
    (b_render_dir / "voice.mp3").write_bytes(b"mp3")

    del_res = test_client.delete(f"/api/jobs/{draft_b_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # Confirm Draft B + its artifacts are gone while Draft A remains completely intact
    assert test_client.get(f"/api/jobs/{draft_b_id}").status_code == 404
    assert not b_asset_dir.exists()
    assert not b_render_dir.exists()
    assert test_client.delete(f"/api/jobs/{draft_b_id}").status_code == 404

    still_a = test_client.get(f"/api/jobs/{draft_a_id}")
    assert still_a.status_code == 200
    assert still_a.json()["status"] == "SCRIPT_DRAFTED"

    # 5. Published jobs must NOT appear in drafts_only listing
    db_manager.update_job_status(draft_a_id, JobStatus.PUBLISHED)
    after_pub_drafts = {j["job_id"] for j in test_client.get("/api/jobs?drafts_only=true").json()}
    assert draft_a_id not in after_pub_drafts
    all_jobs = {j["job_id"] for j in test_client.get("/api/jobs").json()}
    assert draft_a_id in all_jobs

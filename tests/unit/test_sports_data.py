"""Unit tests for Football-Data v4 and Jolpica F1 official structured data clients."""
from datetime import datetime, timezone
import json
from unittest.mock import MagicMock, patch
import pytest

from pipeline.db import DatabaseManager
from pipeline.sources_stage import SourcesPipelineStage
from pipeline.sources_trust import SourceTrustManager
from pipeline.sports_data import FootballDataClient, JolpicaF1Client, OfficialSportsDataService
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus, SourceTier, SportType, StageName


@pytest.mark.asyncio
async def test_football_data_client_grounding_and_discovery():
    client = FootballDataClient(api_key="test_fd_key")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    matches_payload = {
        "matches": [
            {
                "id": 99001,
                "utcDate": now_iso,
                "status": "FINISHED",
                "matchday": 14,
                "competition": {"id": 2021, "name": "Premier League", "code": "PL"},
                "homeTeam": {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "tla": "ARS"},
                "awayTeam": {"id": 61, "name": "Chelsea FC", "shortName": "Chelsea", "tla": "CHE"},
                "score": {
                    "winner": "HOME_TEAM",
                    "fullTime": {"home": 3, "away": 1},
                    "halfTime": {"home": 2, "away": 0},
                },
            }
        ]
    }

    mock_resp = MagicMock(status_code=200, json=lambda: matches_payload)
    with patch("httpx.AsyncClient.get", return_value=mock_resp):
        articles = await client.build_discovery_articles(max_age_hours=24)
        assert len(articles) == 1
        assert articles[0].source_tier == SourceTier.TIER_1
        assert "Arsenal 3-1 Chelsea" in articles[0].title

        source = await client.build_grounding_source(
            job_id="job_fd_1",
            headline="Arsenal defeat Chelsea in North London thriller",
            entities=["Arsenal", "Chelsea"],
        )

    assert source is not None
    assert source.source_tier == SourceTier.TIER_1
    assert source.domain == "api.football-data.org"
    assert source.is_allowlisted is True
    assert "Arsenal FC 3-1 Chelsea FC" in source.cleaned_text
    assert "Arsenal FC won the match." in source.cleaned_text


@pytest.mark.asyncio
async def test_jolpica_f1_client_grounding_and_discovery():
    client = JolpicaF1Client()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    race_payload = {
        "MRData": {
            "RaceTable": {
                "Races": [
                    {
                        "season": "2026",
                        "round": "23",
                        "raceName": "Qatar Grand Prix",
                        "date": today_str,
                        "time": "16:00:00Z",
                        "Circuit": {
                            "circuitName": "Lusail International Circuit",
                            "Location": {"locality": "Lusail", "country": "Qatar"},
                        },
                        "Results": [
                            {
                                "position": "1",
                                "laps": "57",
                                "Driver": {"givenName": "Andrea Kimi", "familyName": "Antonelli"},
                                "Constructor": {"name": "Mercedes"},
                                "Time": {"time": "1:23:58.209"},
                                "FastestLap": {"rank": "1", "lap": "37", "Time": {"time": "1:25.407"}},
                            },
                            {
                                "position": "2",
                                "laps": "57",
                                "Driver": {"givenName": "George", "familyName": "Russell"},
                                "Constructor": {"name": "Mercedes"},
                                "Time": {"time": "+2.410"},
                            },
                        ],
                    }
                ]
            }
        }
    }
    quali_payload = {
        "MRData": {
            "RaceTable": {
                "Races": [
                    {
                        "QualifyingResults": [
                            {
                                "position": "1",
                                "Driver": {"givenName": "George", "familyName": "Russell"},
                                "Constructor": {"name": "Mercedes"},
                                "Q3": "1:20.111",
                            }
                        ]
                    }
                ]
            }
        }
    }
    ds_payload = {
        "MRData": {
            "StandingsTable": {
                "StandingsLists": [
                    {
                        "DriverStandings": [
                            {
                                "position": "1",
                                "points": "427",
                                "wins": "10",
                                "Driver": {"givenName": "Andrea Kimi", "familyName": "Antonelli"},
                            }
                        ]
                    }
                ]
            }
        }
    }
    cs_payload = {
        "MRData": {
            "StandingsTable": {
                "StandingsLists": [
                    {
                        "ConstructorStandings": [
                            {"position": "1", "points": "710", "wins": "14", "Constructor": {"name": "Mercedes"}}
                        ]
                    }
                ]
            }
        }
    }

    async def fake_get(self, url, **kwargs):
        if "qualifying.json" in url:
            return MagicMock(status_code=200, json=lambda: quali_payload)
        if "driverStandings.json" in url:
            return MagicMock(status_code=200, json=lambda: ds_payload)
        if "constructorStandings.json" in url:
            return MagicMock(status_code=200, json=lambda: cs_payload)
        return MagicMock(status_code=200, json=lambda: race_payload)

    with patch("httpx.AsyncClient.get", new=fake_get):
        art = await client.build_discovery_article(max_age_hours=48)
        assert art is not None
        assert art.source_tier == SourceTier.TIER_1
        assert "Qatar Grand Prix" in art.title

        source = await client.build_grounding_source(
            job_id="job_f1_1",
            headline="Antonelli claims victory at Qatar Grand Prix",
            entities=["Antonelli", "Qatar Grand Prix"],
        )

    assert source is not None
    assert source.source_tier == SourceTier.TIER_1
    assert source.domain == "api.jolpi.ca"
    assert "Lusail International Circuit" in source.cleaned_text
    assert "Qualifying pole position was taken by George Russell" in source.cleaned_text
    assert "427 pts" in source.cleaned_text


@pytest.mark.asyncio
async def test_sources_stage_enriches_with_official_sports_data(
    db_manager: DatabaseManager,
    state_machine: PipelineStateMachine,
):
    job = state_machine.create_new_job(SportType.F1, job_id="job_f1_enrich")
    state_machine.transition_job(job.job_id, JobStatus.RANKED)
    state_machine.transition_job(job.job_id, JobStatus.TOPIC_CHOSEN)

    db_manager.record_stage_run(
        job_id=job.job_id,
        stage_name=StageName.RANKING,
        input_data={},
        output_data={
            "chosen_topic": {
                "cluster_id": "c_f1",
                "primary_headline": "Qatar Grand Prix Race Report",
                "entities": ["Qatar Grand Prix"],
                "articles": [
                    {
                        "url": "https://api.jolpi.ca/ergast/f1/2026/23/results.json",
                        "title": "Official F1 Classification",
                        "published_at": "2026-11-29T16:00:00Z",
                    }
                ],
            }
        },
    )

    mock_service = OfficialSportsDataService()

    async def fake_enrich(job_id, sport, chosen_topic):
        from schemas.sources import StoredSource
        return StoredSource(
            source_id=f"src_{job_id}_jolpica",
            job_id=job_id,
            url="https://api.jolpi.ca/ergast/f1/2026/23/results.json",
            domain="api.jolpi.ca",
            source_tier=SourceTier.TIER_1,
            is_allowlisted=True,
            cleaned_text="Official F1 race classification for Qatar Grand Prix.",
        )

    mock_service.enrich_chosen_topic = fake_enrich  # type: ignore

    stage = SourcesPipelineStage(
        db=db_manager,
        state_machine=state_machine,
        sports_data=mock_service,
        enable_official_apis=True,
    )
    result = await stage.fetch_and_store_sources_for_job(job.job_id)

    assert result.total_sources == 1
    assert result.tier_1_count == 1
    assert result.sources[0].domain == "api.jolpi.ca"
    assert SourceTrustManager().get_tier("https://api.jolpi.ca/ergast/f1/2026/23/results.json") == SourceTier.TIER_1
    assert SourceTrustManager().get_tier("https://api.football-data.org/v4/matches/1") == SourceTier.TIER_1


@pytest.mark.asyncio
async def test_jolpica_skips_mismatched_grand_prix_event():
    """Verify Jolpica returns None when /current/last/ is Qatar GP but headline asks about Abu Dhabi GP."""
    client = JolpicaF1Client()
    race_payload = {
        "MRData": {
            "RaceTable": {
                "Races": [
                    {
                        "season": "2026",
                        "round": "22",
                        "raceName": "Qatar Grand Prix",
                        "date": "2026-11-29",
                        "Circuit": {
                            "circuitName": "Lusail International Circuit",
                            "Location": {"locality": "Lusail", "country": "Qatar"},
                        },
                        "Results": [
                            {
                                "position": "1",
                                "Driver": {"givenName": "Andrea Kimi", "familyName": "Antonelli"},
                                "Constructor": {"name": "Mercedes"},
                            }
                        ],
                    }
                ]
            }
        }
    }

    async def fake_get(self, url, **kwargs):
        if "qualifying.json" in url:
            return MagicMock(status_code=200, json=lambda: {"MRData": {"RaceTable": {"Races": []}}})
        if "Standings" in url:
            return MagicMock(status_code=200, json=lambda: {"MRData": {"StandingsTable": {"StandingsLists": []}}})
        return MagicMock(status_code=200, json=lambda: race_payload)

    with patch("httpx.AsyncClient.get", new=fake_get):
        src = await client.build_grounding_source(
            job_id="job_b58_repro",
            headline="F1 rivals applaud Hadjar's maiden pole position in Abu Dhabi",
            entities=["Isack Hadjar", "Abu Dhabi Grand Prix"],
        )

    assert src is None

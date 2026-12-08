"""Official structured sports data clients (Football-Data.org v4 & Jolpica F1).

Provides Tier 1 official match scores, race results, qualifying pole positions,
and championship standings for discovery and deterministic fact grounding.
"""
import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import os
import re
from typing import Any, Dict, List, Optional
import httpx

from app.logging_config import get_logger
from schemas.common import SourceTier, SportType
from schemas.discovery import DiscoveredArticle
from schemas.sources import StoredSource

logger = get_logger(__name__)

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
JOLPICA_F1_BASE_URL = "https://api.jolpi.ca/ergast/f1"

# Major leagues prioritized for Football-Data discovery summaries
PRIORITY_COMPETITION_CODES = {"PL", "CL", "PD", "BL1", "SA", "FL1", "EC", "WC"}


def _job_scoped_source_id(job_id: str, url: str) -> str:
    return f"src_{hashlib.sha256(f'{job_id}|{url}'.encode('utf-8')).hexdigest()[:12]}"


def _safe_response_json(resp: Any) -> Optional[Dict[str, Any]]:
    """Safely parse response JSON without leaving AsyncMock coroutines unawaited."""
    parsed = resp.json()
    if inspect.isawaitable(parsed):
        if inspect.iscoroutine(parsed):
            parsed.close()
        return None
    return parsed if isinstance(parsed, dict) else None


def _team_matches_context(team: Dict[str, Any], context_lower: str) -> bool:
    """Check whether a team dictionary's name/shortName appears cleanly in topic text."""
    for field in ("name", "shortName"):
        val = (team.get(field) or "").strip().lower()
        if len(val) >= 4 and re.search(rf"\b{re.escape(val)}\b", context_lower):
            return True
    tla = (team.get("tla") or "").strip().lower()
    if len(tla) == 3 and re.search(rf"\b{re.escape(tla)}\b", context_lower):
        return True
    return False


class FootballDataClient:
    """Async client for Football-Data.org API v4 (requires FOOTBALL_DATA_API_KEY)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = FOOTBALL_DATA_BASE_URL,
        timeout_seconds: float = 10.0,
    ):
        self.api_key = api_key if api_key is not None else os.getenv("FOOTBALL_DATA_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        return bool(self.api_key and self.api_key.strip())

    def _headers(self) -> Dict[str, str]:
        return {
            "X-Auth-Token": self.api_key or "",
            "Accept": "application/json",
        }

    async def fetch_recent_matches(self, days_back: int = 5) -> List[Dict[str, Any]]:
        """Fetch recent matches within a rolling UTC date window (free tier allows up to 10 days)."""
        if not self.is_available():
            return []

        safe_days = min(9, max(1, days_back))
        now = datetime.now(timezone.utc)
        date_from = (now - timedelta(days=safe_days)).strftime("%Y-%m-%d")
        date_to = now.strftime("%Y-%m-%d")

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(
                    f"{self.base_url}/matches",
                    params={"dateFrom": date_from, "dateTo": date_to},
                    headers=self._headers(),
                )
                if resp.status_code != 200:
                    logger.warning("Football-Data API /matches returned HTTP %d", resp.status_code)
                    return []
                data = _safe_response_json(resp)
                return (data or {}).get("matches", [])
        except Exception as e:
            logger.debug("Football-Data API error: %s", str(e))
            return []

    async def fetch_match_by_id(self, match_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single match record by ID."""
        if not self.is_available() or not match_id:
            return None

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(
                    f"{self.base_url}/matches/{match_id}",
                    headers=self._headers(),
                )
                if resp.status_code == 200:
                    return _safe_response_json(resp)
        except Exception as e:
            logger.debug("Football-Data match %s error: %s", match_id, str(e))
        return None

    async def build_discovery_articles(
        self,
        max_age_hours: int = 24,
        max_items: int = 4,
    ) -> List[DiscoveredArticle]:
        """Convert recent finished Football-Data matches into Tier 1 discovery candidates."""
        days = max(1, min(9, (max_age_hours + 23) // 24))
        matches = await self.fetch_recent_matches(days_back=days)
        if not matches:
            return []

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=max_age_hours)
        articles: List[DiscoveredArticle] = []

        # Prioritize top competitions and finished matches
        def _sort_key(m: Dict[str, Any]):
            comp_code = m.get("competition", {}).get("code", "")
            is_priority = 0 if comp_code in PRIORITY_COMPETITION_CODES else 1
            return (is_priority, m.get("utcDate", ""))

        for m in sorted(matches, key=_sort_key):
            if m.get("status") != "FINISHED":
                continue

            utc_raw = m.get("utcDate")
            try:
                pub_dt = datetime.fromisoformat(utc_raw.replace("Z", "+00:00")) if utc_raw else now
            except Exception:
                pub_dt = now
            if pub_dt < cutoff:
                continue

            home = m.get("homeTeam", {}).get("shortName") or m.get("homeTeam", {}).get("name", "Home")
            away = m.get("awayTeam", {}).get("shortName") or m.get("awayTeam", {}).get("name", "Away")
            ft = m.get("score", {}).get("fullTime", {})
            h_score = ft.get("home")
            a_score = ft.get("away")
            if h_score is None or a_score is None:
                continue

            comp = m.get("competition", {}).get("name", "Football")
            match_id = m.get("id")
            if not match_id:
                continue

            title = f"{comp}: {home} {h_score}-{a_score} {away} (Official Match Result)"
            articles.append(
                DiscoveredArticle(
                    title=title,
                    url=f"{self.base_url}/matches/{match_id}",
                    domain="api.football-data.org",
                    published_at=pub_dt,
                    summary=f"Official {comp} full-time score: {home} {h_score}-{a_score} {away}.",
                    source_tier=SourceTier.TIER_1,
                    sport=SportType.FOOTBALL,
                )
            )
            if len(articles) >= max_items:
                break

        return articles

    async def build_grounding_source(
        self,
        job_id: str,
        headline: str,
        entities: List[str],
        match_id: Optional[str] = None,
    ) -> Optional[StoredSource]:
        """Build a Tier 1 StoredSource with official match score lines relevant to the topic."""
        if not self.is_available():
            return None

        relevant: List[Dict[str, Any]] = []
        if match_id:
            single = await self.fetch_match_by_id(match_id)
            if single:
                relevant.append(single)

        if not relevant:
            context_lower = f"{headline} {' '.join(entities)}".lower()
            matches = await self.fetch_recent_matches(days_back=7)
            for m in sorted(matches, key=lambda x: x.get("utcDate", ""), reverse=True):
                if m.get("status") not in ("FINISHED", "IN_PLAY", "PAUSED"):
                    continue
                home = m.get("homeTeam", {})
                away = m.get("awayTeam", {})
                if _team_matches_context(home, context_lower) or _team_matches_context(away, context_lower):
                    relevant.append(m)
                if len(relevant) >= 3:
                    break

        if not relevant:
            return None

        lines: List[str] = ["Official Football-Data.org Match Grounding (Tier 1):"]
        for m in relevant:
            comp = m.get("competition", {}).get("name", "Football")
            home_name = m.get("homeTeam", {}).get("name", "Home Team")
            away_name = m.get("awayTeam", {}).get("name", "Away Team")
            date_str = (m.get("utcDate") or "")[:10]
            matchday = m.get("matchday")
            ft = m.get("score", {}).get("fullTime", {})
            ht = m.get("score", {}).get("halfTime", {})
            winner_code = m.get("score", {}).get("winner")

            winner_sentence = "The match ended in a draw."
            if winner_code == "HOME_TEAM":
                winner_sentence = f"{home_name} won the match."
            elif winner_code == "AWAY_TEAM":
                winner_sentence = f"{away_name} won the match."

            md_clause = f" on Matchday {matchday}" if matchday else ""
            ht_clause = (
                f" Half-time score was {home_name} {ht.get('home')}-{ht.get('away')} {away_name}."
                if ht.get("home") is not None and ht.get("away") is not None
                else ""
            )

            lines.append(
                f"In {comp}{md_clause} on {date_str}, {home_name} played {away_name} with final score "
                f"{home_name} {ft.get('home')}-{ft.get('away')} {away_name}.{ht_clause} {winner_sentence}"
            )

        text = "\n".join(lines).strip()
        first_id = relevant[0].get("id", "recent")
        source_url = f"{self.base_url}/matches/{first_id}"

        return StoredSource(
            source_id=_job_scoped_source_id(job_id, source_url),
            job_id=job_id,
            url=source_url,
            domain="api.football-data.org",
            source_tier=SourceTier.TIER_1,
            is_allowlisted=True,
            title=f"Official Match Data: {relevant[0].get('competition', {}).get('name', 'Football')}",
            cleaned_text=text,
            published_at=relevant[0].get("utcDate"),
        )


class JolpicaF1Client:
    """Async keyless client for Jolpica F1 API (community Ergast F1 successor)."""

    def __init__(
        self,
        base_url: str = JOLPICA_F1_BASE_URL,
        timeout_seconds: float = 10.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def _get_json(self, path: str) -> Optional[Dict[str, Any]]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.get(url, headers={"Accept": "application/json"})
                if resp.status_code == 200:
                    return _safe_response_json(resp)
                logger.debug("Jolpica F1 %s returned HTTP %d", url, resp.status_code)
        except Exception as e:
            logger.debug("Jolpica F1 error for %s: %s", url, str(e))
        return None

    async def fetch_latest_race_results(self) -> Optional[Dict[str, Any]]:
        data = await self._get_json("current/last/results.json")
        races = (data or {}).get("MRData", {}).get("RaceTable", {}).get("Races", [])
        return races[0] if races else None

    async def fetch_latest_qualifying(self) -> Optional[Dict[str, Any]]:
        data = await self._get_json("current/last/qualifying.json")
        races = (data or {}).get("MRData", {}).get("RaceTable", {}).get("Races", [])
        return races[0] if races else None

    async def fetch_driver_standings(self, limit: int = 5) -> List[Dict[str, Any]]:
        data = await self._get_json("current/driverStandings.json")
        lists = (data or {}).get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
        if not lists:
            return []
        return lists[0].get("DriverStandings", [])[:limit]

    async def fetch_constructor_standings(self, limit: int = 5) -> List[Dict[str, Any]]:
        data = await self._get_json("current/constructorStandings.json")
        lists = (data or {}).get("MRData", {}).get("StandingsTable", {}).get("StandingsLists", [])
        if not lists:
            return []
        return lists[0].get("ConstructorStandings", [])[:limit]

    async def build_discovery_article(self, max_age_hours: int = 24) -> Optional[DiscoveredArticle]:
        """Return an official Tier 1 discovery candidate for the latest F1 race if within max_age_hours."""
        race = await self.fetch_latest_race_results()
        if not race or not race.get("Results"):
            return None

        date_str = race.get("date", "")
        time_str = race.get("time", "12:00:00Z")
        try:
            pub_dt = datetime.fromisoformat(f"{date_str}T{time_str}".replace("Z", "+00:00"))
        except Exception:
            return None

        now = datetime.now(timezone.utc)
        if pub_dt < (now - timedelta(hours=max_age_hours)):
            return None

        winner = race["Results"][0]
        driver = winner.get("Driver", {})
        driver_name = f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip()
        constructor = winner.get("Constructor", {}).get("name", "")
        race_name = race.get("raceName", "Grand Prix")
        season = race.get("season", "")
        round_num = race.get("round", "last")
        circuit = race.get("Circuit", {}).get("circuitName", "")

        url = f"{self.base_url}/{season}/{round_num}/results.json"
        return DiscoveredArticle(
            title=f"{driver_name} wins the {season} {race_name} for {constructor}",
            url=url,
            domain="api.jolpi.ca",
            published_at=pub_dt,
            summary=f"Official FIA/Formula 1 race classification at {circuit}: {driver_name} ({constructor}) finishes P1.",
            source_tier=SourceTier.TIER_1,
            sport=SportType.F1,
        )

    @staticmethod
    def race_matches_topic(race_identity_text: str, topic_text: str) -> bool:
        """Return False if topic names a specific Grand Prix/circuit that conflicts with this race."""
        context_lower = (topic_text or "").lower()
        identity_lower = (race_identity_text or "").lower()
        gp_phrases = re.findall(r"\b([a-z]{3,}(?:\s+[a-z]{3,})?)\s+(?:grand\s+prix|gp)\b", context_lower)
        known_f1_venues = {
            "abu dhabi", "yas marina", "qatar", "lusail", "bahrain", "sakhir", "saudi", "jeddah",
            "australian", "australia", "melbourne", "japanese", "suzuka", "chinese", "shanghai",
            "miami", "emilia romagna", "imola", "monaco", "canadian", "montreal", "spanish",
            "barcelona", "austrian", "spielberg", "british", "silverstone", "hungarian", "budapest",
            "belgian", "spa", "dutch", "zandvoort", "italian", "monza", "azerbaijan", "baku",
            "singapore", "marina bay", "united states", "austin", "mexico", "sao paulo",
            "interlagos", "brazilian", "las vegas",
        }
        mentioned_locations = {
            p.strip() for p in gp_phrases if p.strip() not in {"the", "this", "last", "next", "maiden", "first", "final"}
        } | {loc for loc in known_f1_venues if re.search(rf"\b{re.escape(loc)}\b", context_lower)}

        if mentioned_locations and not any(loc in identity_lower for loc in mentioned_locations):
            return False
        return True

    async def build_grounding_source(
        self,
        job_id: str,
        headline: str,
        entities: List[str],
    ) -> Optional[StoredSource]:
        """Build a Tier 1 StoredSource with latest F1 race classification, pole sitter, and standings."""
        race, quali, d_standings, c_standings = await asyncio.gather(
            self.fetch_latest_race_results(),
            self.fetch_latest_qualifying(),
            self.fetch_driver_standings(limit=5),
            self.fetch_constructor_standings(limit=5),
        )
        if not race:
            return None

        context_lower = f"{headline} {' '.join(entities)}".lower()
        race_name = race.get("raceName", "")
        circuit_name = race.get("Circuit", {}).get("circuitName", "")
        locality = race.get("Circuit", {}).get("Location", {}).get("locality", "")
        country = race.get("Circuit", {}).get("Location", {}).get("country", "")
        results = race.get("Results", [])

        # Guard against cross-Grand-Prix contamination (e.g. Jolpica returning last week's Qatar GP
        # while current news covers this weekend's Abu Dhabi Grand Prix qualifying).
        race_identity_text = f"{race_name} {circuit_name} {locality} {country}".lower()
        if not self.race_matches_topic(race_identity_text, context_lower):
            logger.info("Skipping Jolpica %s (%s) grounding because topic references another GP", race_name, locality)
            return None

        top_drivers = {
            (r.get("Driver", {}).get("familyName") or "").lower()
            for r in results[:5]
        } | {
            (d.get("Driver", {}).get("familyName") or "").lower()
            for d in d_standings[:5]
        }
        top_constructors = {
            (r.get("Constructor", {}).get("name") or "").lower()
            for r in results[:5]
        }
        keywords = {
            race_name.lower(), circuit_name.lower(), locality.lower(), country.lower(),
            "championship", "standings", "points", "title", "podium", "grand prix", "formula 1", "f1",
        }
        keywords = {k for k in keywords if len(k) >= 2} | {d for d in top_drivers if d} | {c for c in top_constructors if c}

        if not any(re.search(rf"\b{re.escape(k)}\b", context_lower) for k in keywords):
            return None

        season = race.get("season", "")
        round_num = race.get("round", "last")
        date_str = race.get("date", "")
        lines: List[str] = [
            f"Official Formula 1 Classification via Jolpica API (Tier 1) — {season} {race_name} (Round {round_num}) at {circuit_name} on {date_str}:"
        ]

        # Podium & race winner
        if results:
            podium_parts: List[str] = []
            for r in results[:3]:
                drv = r.get("Driver", {})
                name = f"{drv.get('givenName', '')} {drv.get('familyName', '')}".strip()
                team = r.get("Constructor", {}).get("name", "")
                t_val = r.get("Time", {}).get("time", "")
                time_txt = f" ({t_val})" if t_val else ""
                podium_parts.append(f"P{r.get('position')}: {name} for {team}{time_txt}")
            winner_laps = results[0].get("laps")
            laps_txt = f" over {winner_laps} laps" if winner_laps else ""
            lines.append(f"Race Podium for the {season} {race_name}{laps_txt}: " + "; ".join(podium_parts) + ".")

            # Fastest lap
            fastest = next((r for r in results if r.get("FastestLap", {}).get("rank") == "1"), None)
            if fastest:
                f_drv = fastest.get("Driver", {})
                f_name = f"{f_drv.get('givenName', '')} {f_drv.get('familyName', '')}".strip()
                fl = fastest["FastestLap"]
                fl_time = fl.get("Time", {}).get("time", "")
                fl_lap = fl.get("lap", "")
                if fl_time:
                    lines.append(
                        f"Fastest lap in the {season} {race_name} was set by {f_name} on lap {fl_lap} with a time of {fl_time}."
                    )

        # Pole position from qualifying
        if quali and quali.get("QualifyingResults"):
            pole = quali["QualifyingResults"][0]
            p_drv = pole.get("Driver", {})
            p_name = f"{p_drv.get('givenName', '')} {p_drv.get('familyName', '')}".strip()
            p_team = pole.get("Constructor", {}).get("name", "")
            q3_time = pole.get("Q3") or pole.get("Q2") or pole.get("Q1") or ""
            q_txt = f" with {q3_time}" if q3_time else ""
            lines.append(
                f"Qualifying pole position was taken by {p_name} ({p_team}){q_txt} for the {season} {race_name}."
            )

        # Championship standings
        if d_standings:
            ds_parts = [
                f"{d.get('position')}. {d['Driver'].get('givenName', '')} {d['Driver'].get('familyName', '')} ({d.get('points')} pts, {d.get('wins')} wins)"
                for d in d_standings[:3]
                if d.get("Driver")
            ]
            if ds_parts:
                lines.append("Drivers' Championship Top 3: " + "; ".join(ds_parts) + ".")

        if c_standings:
            cs_parts = [
                f"{c.get('position')}. {c['Constructor'].get('name', '')} ({c.get('points')} pts, {c.get('wins')} wins)"
                for c in c_standings[:3]
                if c.get("Constructor")
            ]
            if cs_parts:
                lines.append("Constructors' Championship Top 3: " + "; ".join(cs_parts) + ".")

        url = f"{self.base_url}/{season}/{round_num}/results.json"
        return StoredSource(
            source_id=_job_scoped_source_id(job_id, url),
            job_id=job_id,
            url=url,
            domain="api.jolpi.ca",
            source_tier=SourceTier.TIER_1,
            is_allowlisted=True,
            title=f"Official F1 Results: {season} {race_name}",
            cleaned_text="\n".join(lines),
            published_at=f"{date_str}T{race.get('time', '12:00:00Z')}" if date_str else None,
        )


class OfficialSportsDataService:
    """Facade routing official structured data calls for Football and Formula 1."""

    def __init__(
        self,
        football_client: Optional[FootballDataClient] = None,
        f1_client: Optional[JolpicaF1Client] = None,
        allow_noncommercial_f1: bool = True,
    ):
        self.football = football_client or FootballDataClient()
        self.f1 = f1_client or JolpicaF1Client()
        self.allow_noncommercial_f1 = allow_noncommercial_f1

    @staticmethod
    def is_official_api_url(url: str) -> bool:
        """Identify URLs owned by structured JSON sports APIs (not HTML web pages)."""
        lower = (url or "").lower()
        return "api.football-data.org" in lower or "api.jolpi.ca" in lower

    async def discover_articles(
        self,
        sport: SportType,
        max_age_hours: int = 24,
    ) -> List[DiscoveredArticle]:
        """Fetch official Tier 1 candidates for the requested sport."""
        if sport == SportType.FOOTBALL and self.football.is_available():
            return await self.football.build_discovery_articles(max_age_hours=max_age_hours)
        if sport == SportType.F1 and self.allow_noncommercial_f1:
            art = await self.f1.build_discovery_article(max_age_hours=max_age_hours)
            return [art] if art else []
        return []

    async def enrich_chosen_topic(
        self,
        job_id: str,
        sport: SportType,
        chosen_topic: Dict[str, Any],
    ) -> Optional[StoredSource]:
        """Fetch a Tier 1 structured StoredSource matching the chosen topic."""
        headline = chosen_topic.get("primary_headline", "")
        entities = chosen_topic.get("entities", []) or []
        articles = chosen_topic.get("articles", []) or []

        if sport == SportType.FOOTBALL and self.football.is_available():
            match_id = None
            for art in articles:
                u = art.get("url", "")
                m = re.search(r"api\.football-data\.org/v4/matches/(\d+)", u)
                if m:
                    match_id = m.group(1)
                    break
            return await self.football.build_grounding_source(
                job_id=job_id,
                headline=headline,
                entities=entities,
                match_id=match_id,
            )

        if sport == SportType.F1 and self.allow_noncommercial_f1:
            return await self.f1.build_grounding_source(
                job_id=job_id,
                headline=headline,
                entities=entities,
            )

        return None

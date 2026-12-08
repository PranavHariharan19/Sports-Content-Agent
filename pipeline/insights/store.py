"""Commercial-safe historical sports data ingestion and local warehouse (Cricsheet, OpenFootball, official standings)."""
from datetime import datetime, timezone
import hashlib
import io
import json
import zipfile
from typing import Any, Dict, List, Optional
import httpx

from app.logging_config import get_logger
from pipeline.db import DatabaseManager

logger = get_logger(__name__)

# Free, commercially permitted open datasets:
# - Cricsheet (ODC-By / CC BY 4.0 with attribution)
# - OpenFootball football.json (CC0 1.0 Public Domain)
CRICSHEET_RECENT_ZIP = "https://cricsheet.org/downloads/recently_added_7_json.zip"
OPENFOOTBALL_BASE = "https://raw.githubusercontent.com/openfootball/football.json/master"


class HistoricalSportsStore:
    """Manages SQLite historical match & result caches from commercially permitted sources."""

    def __init__(self, db: DatabaseManager, timeout: float = 12.0):
        self.db = db
        self.timeout = timeout

    @staticmethod
    def attribution_for_dataset(dataset: str) -> str:
        ds = (dataset or "").lower()
        if ds.startswith("cricsheet"):
            return "Match data courtesy of Cricsheet (ODC-By)"
        if ds.startswith("openfootball"):
            return "Competition data from OpenFootball (CC0 1.0)"
        if ds.startswith("football-data"):
            return "Fixture data via football-data.org"
        return f"Structured sports data ({dataset})"

    def ingest_cricsheet_match_payload(self, match_json: Dict[str, Any], filename_key: str = "") -> Optional[Dict[str, Any]]:
        """Normalize a single Cricsheet JSON match object into a historical_matches row."""
        info = match_json.get("info") or {}
        teams = info.get("teams") or []
        dates = info.get("dates") or []
        if len(teams) < 2 or not dates:
            return None

        match_date = str(dates[0])
        team1, team2 = str(teams[0]), str(teams[1])
        outcome = info.get("outcome") or {}
        winner = outcome.get("winner")
        event = (info.get("event") or {}).get("name") or info.get("match_type") or "Cricket"

        # Aggregate simple inning totals from deliveries when available
        inning_totals: List[Dict[str, Any]] = []
        for inn in match_json.get("innings", []) or []:
            runs = 0
            wickets = 0
            balls = 0
            for over in inn.get("overs", []) or []:
                for d in over.get("deliveries", []) or []:
                    runs += int((d.get("runs") or {}).get("total", 0))
                    balls += 1
                    wickets += len(d.get("wickets") or [])
            inning_totals.append({
                "team": inn.get("team"),
                "runs": runs,
                "wickets": wickets,
                "balls": balls,
            })

        rec_key = filename_key or hashlib.sha256(f"cs|{event}|{match_date}|{team1}|{team2}".encode()).hexdigest()[:16]
        row = {
            "record_key": f"cricsheet_{rec_key}",
            "sport": "cricket",
            "competition": str(event),
            "match_date": match_date,
            "team_or_player_1": team1,
            "team_or_player_2": team2,
            "winner": str(winner) if winner else None,
            "payload": {
                "match_type": info.get("match_type"),
                "venue": info.get("venue"),
                "outcome_by": outcome.get("by", {}),
                "player_of_match": info.get("player_of_match", []),
                "innings": inning_totals,
            },
            "source_dataset": "cricsheet",
        }
        return row

    async def sync_cricsheet_recent(self, max_matches: int = 25) -> int:
        """Download recent Cricsheet JSON archive (ODC-By) and index matches into SQLite."""
        rows: List[Dict[str, Any]] = []
        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                resp = await client.get(CRICSHEET_RECENT_ZIP)
                resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                json_names = [n for n in zf.namelist() if n.endswith(".json")][:max_matches]
                for name in json_names:
                    try:
                        parsed = json.loads(zf.read(name).decode("utf-8"))
                        row = self.ingest_cricsheet_match_payload(parsed, filename_key=name.replace(".json", ""))
                        if row:
                            rows.append(row)
                    except Exception:
                        continue
            if rows:
                self.db.upsert_historical_matches(rows)
            logger.info("Synced %d Cricsheet recent matches (ODC-By)", len(rows))
        except Exception as e:
            logger.warning("Cricsheet recent sync failed: %s", str(e))
        return len(rows)

    def ingest_openfootball_payload(self, league_json: Dict[str, Any], competition_name: Optional[str] = None) -> int:
        """Normalize OpenFootball CC0 season JSON into historical_matches."""
        comp = competition_name or league_json.get("name") or "Football"
        matches = league_json.get("matches") or []
        rows: List[Dict[str, Any]] = []
        for idx, m in enumerate(matches):
            t1 = str(m.get("team1") or "").strip()
            t2 = str(m.get("team2") or "").strip()
            mdate = str(m.get("date") or "").strip()
            if not (t1 and t2 and mdate):
                continue
            ft = (m.get("score") or {}).get("ft")
            if not (isinstance(ft, list) and len(ft) == 2):
                continue
            g1, g2 = int(ft[0]), int(ft[1])
            winner = t1 if g1 > g2 else (t2 if g2 > g1 else "DRAW")
            key = hashlib.sha256(f"of|{comp}|{mdate}|{t1}|{t2}".encode()).hexdigest()[:16]
            rows.append({
                "record_key": f"openfootball_{key}",
                "sport": "football",
                "competition": str(comp),
                "match_date": mdate,
                "team_or_player_1": t1,
                "team_or_player_2": t2,
                "winner": winner,
                "payload": {
                    "round": m.get("round"),
                    "goals_1": g1,
                    "goals_2": g2,
                },
                "source_dataset": "openfootball",
            })
        if rows:
            self.db.upsert_historical_matches(rows)
        return len(rows)

    def compute_entity_form_stats(self, sport: str, entity: str, limit: int = 20) -> Dict[str, Any]:
        """Compute deterministic historical win rate, streak, and goal/run baselines for an entity."""
        matches = self.db.query_historical_matches(sport=sport, entity=entity, limit=limit)
        if not matches:
            return {"sample_size": 0, "wins": 0, "draws": 0, "losses": 0, "win_rate": 0.0, "unbeaten_streak": 0}

        ent_low = entity.strip().lower()
        wins = 0
        draws = 0
        losses = 0
        streak = 0
        streak_active = True
        margins: List[int] = []

        for m in matches:
            winner = (m.get("winner") or "").strip().lower()
            is_draw = winner == "draw" or winner == ""
            is_win = bool(winner and winner != "draw" and ent_low in winner)
            if is_win:
                wins += 1
                if streak_active:
                    streak += 1
            elif is_draw and sport == "football":
                draws += 1
                if streak_active:
                    streak += 1
            else:
                losses += 1
                streak_active = False

            p = m.get("payload") or {}
            if "goals_1" in p and "goals_2" in p:
                t1 = (m.get("team_or_player_1") or "").lower()
                g_for = int(p["goals_1"]) if ent_low in t1 else int(p["goals_2"])
                g_ag = int(p["goals_2"]) if ent_low in t1 else int(p["goals_1"])
                margins.append(g_for - g_ag)

        n = len(matches)
        return {
            "sample_size": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "win_rate": round(wins / n, 3),
            "unbeaten_streak": streak,
            "avg_goal_margin": round(sum(margins) / len(margins), 2) if margins else None,
            "source_datasets": sorted({m["source_dataset"] for m in matches}),
        }

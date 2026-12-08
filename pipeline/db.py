from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Generator, List, Optional

from pydantic import BaseModel

from app.logging_config import get_logger
from schemas.common import (
    CorroborationStatus,
    FactType,
    JobStatus,
    SourceTier,
    SportType,
    StageName,
    VerificationVerdict,
)
from schemas.facts import ConflictRecord, ExtractedFact
from schemas.job import JobRecord, StageRunRecord
from schemas.media import MediaAsset, MediaType
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.sources import StoredSource

logger = get_logger(__name__)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    sport TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,
    input_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS llm_cache (
    prompt_hash TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    response_text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_usage (
    usage_date TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    requests_count INTEGER NOT NULL DEFAULT 0,
    tokens_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, provider, model)
);

CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    url TEXT NOT NULL,
    domain TEXT NOT NULL,
    source_tier TEXT NOT NULL,
    is_allowlisted INTEGER NOT NULL DEFAULT 1,
    title TEXT,
    cleaned_text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    published_at TEXT,
    fetched_at TEXT NOT NULL,
    syndication_cluster_id TEXT,
    is_syndicated INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    word_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS facts (
    fact_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    claim TEXT NOT NULL,
    fact_type TEXT NOT NULL,
    normalized_entities_json TEXT NOT NULL DEFAULT '[]',
    normalized_value TEXT,
    source_id TEXT NOT NULL,
    evidence_quote TEXT NOT NULL,
    source_tier TEXT NOT NULL,
    published_at TEXT,
    corroborating_sources_json TEXT NOT NULL DEFAULT '[]',
    corroboration_status TEXT NOT NULL,
    requires_attribution INTEGER NOT NULL DEFAULT 0,
    attribution_outlet TEXT,
    is_hedged INTEGER NOT NULL DEFAULT 0,
    is_temporal INTEGER NOT NULL DEFAULT 0,
    is_conflicted INTEGER NOT NULL DEFAULT 0,
    discard_reason TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE,
    FOREIGN KEY (source_id) REFERENCES sources(source_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    entity_or_topic TEXT NOT NULL,
    fact_ids_json TEXT NOT NULL,
    conflicting_values_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    resolved INTEGER NOT NULL DEFAULT 0,
    chosen_fact_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS scripts (
    script_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    headline TEXT NOT NULL,
    beats_json TEXT NOT NULL,
    total_words INTEGER NOT NULL,
    estimated_duration_seconds REAL NOT NULL,
    model_used TEXT NOT NULL,
    verifier_model_used TEXT NOT NULL,
    lint_passed INTEGER NOT NULL,
    all_supported INTEGER NOT NULL,
    is_approved INTEGER NOT NULL DEFAULT 0,
    approved_at TEXT,
    override_logs_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS media_assets (
    asset_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    beat_id INTEGER NOT NULL,
    media_type TEXT NOT NULL,
    file_path TEXT NOT NULL,
    source_provider TEXT NOT NULL,
    attribution TEXT,
    headline TEXT NOT NULL,
    caption_text TEXT NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    width INTEGER NOT NULL DEFAULT 1080,
    height INTEGER NOT NULL DEFAULT 1920,
    query_used TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_stage_runs_job_id ON stage_runs(job_id);
CREATE INDEX IF NOT EXISTS idx_llm_cache_provider ON llm_cache(provider, model);
CREATE INDEX IF NOT EXISTS idx_sources_job_id ON sources(job_id);
CREATE INDEX IF NOT EXISTS idx_sources_syndication ON sources(syndication_cluster_id);
CREATE INDEX IF NOT EXISTS idx_facts_job_id ON facts(job_id);
CREATE INDEX IF NOT EXISTS idx_facts_status ON facts(corroboration_status);
CREATE INDEX IF NOT EXISTS idx_conflicts_job_id ON conflicts(job_id);
CREATE INDEX IF NOT EXISTS idx_scripts_job_id ON scripts(job_id);
CREATE INDEX IF NOT EXISTS idx_media_assets_job_id ON media_assets(job_id);

CREATE TABLE IF NOT EXISTS insights (
    insight_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    insight_type TEXT NOT NULL,
    headline TEXT NOT NULL,
    summary TEXT NOT NULL,
    surprise_score REAL NOT NULL DEFAULT 0.0,
    provenance_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    selected_format TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS rights_ledger (
    rights_id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    source_url TEXT NOT NULL,
    provider TEXT NOT NULL,
    license_spdx TEXT NOT NULL,
    commercial_allowed INTEGER NOT NULL DEFAULT 0,
    attribution_required INTEGER NOT NULL DEFAULT 1,
    attribution_text TEXT,
    share_alike INTEGER NOT NULL DEFAULT 0,
    depicts_identifiable_person INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS publish_history (
    job_id TEXT PRIMARY KEY,
    sport TEXT NOT NULL,
    format_id TEXT NOT NULL,
    headline TEXT NOT NULL,
    script_text TEXT NOT NULL,
    entities_json TEXT NOT NULL DEFAULT '[]',
    insight_type TEXT,
    decision TEXT NOT NULL,
    reason TEXT,
    contains_synthetic_media INTEGER NOT NULL DEFAULT 1,
    youtube_video_id TEXT,
    published_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS analytics_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    sport TEXT NOT NULL,
    format_id TEXT NOT NULL,
    insight_type TEXT,
    views INTEGER NOT NULL DEFAULT 0,
    avg_view_percentage REAL NOT NULL DEFAULT 0.0,
    ctr REAL NOT NULL DEFAULT 0.0,
    subscribers_gained INTEGER NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_matches (
    record_key TEXT PRIMARY KEY,
    sport TEXT NOT NULL,
    competition TEXT NOT NULL,
    match_date TEXT NOT NULL,
    team_or_player_1 TEXT NOT NULL,
    team_or_player_2 TEXT,
    winner TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    source_dataset TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_insights_job_id ON insights(job_id);
CREATE INDEX IF NOT EXISTS idx_rights_job_id ON rights_ledger(job_id);
CREATE INDEX IF NOT EXISTS idx_publish_history_time ON publish_history(published_at);
CREATE INDEX IF NOT EXISTS idx_analytics_format ON analytics_snapshots(sport, format_id);
CREATE INDEX IF NOT EXISTS idx_historical_sport_date ON historical_matches(sport, match_date);
"""

_DEFAULT_DEV_SIGNING_KEY = b"sports-content-studio-local-dev-snapshot-key-v1"


def get_snapshot_signing_key() -> bytes:
    """Resolve HMAC key for snapshot signing/verification from env or dev fallback."""
    secret = os.environ.get("SNAPSHOT_SIGNING_SECRET", "").strip()
    if secret:
        return secret.encode("utf-8")
    return _DEFAULT_DEV_SIGNING_KEY


def compute_snapshot_hmac(payload: Dict[str, Any], key: Optional[bytes] = None) -> str:
    """Compute canonical HMAC-SHA256 hex digest over snapshot body excluding 'signature'."""
    canonical = {k: v for k, v in payload.items() if k != "signature"}
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hmac.new(key or get_snapshot_signing_key(), encoded, hashlib.sha256).hexdigest()


class DatabaseManager:
    """Manages SQLite connections and queries for the pipeline."""

    def __init__(self, db_path: str | Path = "data/sports_shorts.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self.get_connection() as conn:
            conn.executescript(SCHEMA_SQL)
        logger.info("Initialized database at %s", self.db_path)

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Provide a transactional scope around a series of operations."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # --- Job Operations ---

    def create_job(self, job_id: str, sport: SportType, status: JobStatus = JobStatus.DISCOVERED) -> JobRecord:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, sport, status, created_at, updated_at, error_message)
                VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (job_id, sport.value, status.value, now, now),
            )
        return JobRecord(
            job_id=job_id,
            sport=sport,
            status=status,
            created_at=now,
            updated_at=now,
        )

    @staticmethod
    def _resolve_job_headline(conn: sqlite3.Connection, job_id: str) -> Optional[str]:
        """Resolve human-readable topic headline from latest script or chosen RANKING stage."""
        scr = conn.execute(
            "SELECT headline FROM scripts WHERE job_id = ? ORDER BY created_at DESC LIMIT 1",
            (job_id,),
        ).fetchone()
        if scr and scr["headline"]:
            return str(scr["headline"])

        runs = conn.execute(
            "SELECT output_json FROM stage_runs WHERE job_id = ? AND stage_name = ? ORDER BY id DESC",
            (job_id, StageName.RANKING.value),
        ).fetchall()
        for r in runs:
            try:
                out = json.loads(r["output_json"] or "{}")
                chosen = out.get("chosen_topic")
                if isinstance(chosen, dict) and chosen.get("primary_headline"):
                    return str(chosen["primary_headline"])
            except Exception:
                continue
        return None

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT job_id, sport, status, created_at, updated_at, error_message FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if not row:
                return None
            return JobRecord(
                job_id=row["job_id"],
                sport=SportType(row["sport"]),
                status=JobStatus(row["status"]),
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                error_message=row["error_message"],
                headline=self._resolve_job_headline(conn, row["job_id"]),
            )

    def list_jobs(
        self,
        limit: int = 50,
        sport: Optional[SportType] = None,
        drafts_only: bool = False,
    ) -> List[JobRecord]:
        with self.get_connection() as conn:
            clauses: List[str] = []
            params: List[Any] = []
            if sport:
                clauses.append("sport = ?")
                params.append(sport.value)
            if drafts_only:
                clauses.append("status NOT IN (?, ?, ?)")
                params.extend([JobStatus.DISCOVERED.value, JobStatus.RANKED.value, JobStatus.PUBLISHED.value])
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT job_id, sport, status, created_at, updated_at, error_message FROM jobs {where_sql} ORDER BY updated_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
            return [
                JobRecord(
                    job_id=r["job_id"],
                    sport=SportType(r["sport"]),
                    status=JobStatus(r["status"]),
                    created_at=r["created_at"],
                    updated_at=r["updated_at"],
                    error_message=r["error_message"],
                    headline=self._resolve_job_headline(conn, r["job_id"]),
                )
                for r in rows
            ]

    def delete_job(self, job_id: str) -> bool:
        """Delete a draft/job and all its associated database rows atomically."""
        with self.get_connection() as conn:
            for tbl in ("media_assets", "scripts", "conflicts", "facts", "sources", "stage_runs"):
                conn.execute(f"DELETE FROM {tbl} WHERE job_id = ?", (job_id,))
            cursor = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
            deleted = cursor.rowcount > 0
        if deleted:
            logger.info("Deleted job %s and associated records", job_id)
        return deleted

    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        error_message: Optional[str] = None,
    ) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = ?, updated_at = ?, error_message = ?
                WHERE job_id = ?
                """,
                (status.value, now, error_message, job_id),
            )
            return cursor.rowcount > 0

    # --- Stage Run Operations ---

    def record_stage_run(
        self,
        job_id: str,
        stage_name: StageName,
        input_data: Dict[str, Any] | BaseModel,
        output_data: Dict[str, Any] | BaseModel,
        status: str = "COMPLETED",
    ) -> StageRunRecord:
        now = datetime.now(timezone.utc).isoformat()

        input_json = (
            input_data.model_dump_json()
            if hasattr(input_data, "model_dump_json")
            else json.dumps(input_data, ensure_ascii=False)
        )
        output_json = (
            output_data.model_dump_json()
            if hasattr(output_data, "model_dump_json")
            else json.dumps(output_data, ensure_ascii=False)
        )

        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO stage_runs (job_id, stage_name, input_json, output_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, stage_name.value, input_json, output_json, status, now),
            )
            stage_id = cursor.lastrowid

        return StageRunRecord(
            id=stage_id,
            job_id=job_id,
            stage_name=stage_name,
            input_json=input_json,
            output_json=output_json,
            status=status,
            created_at=now,
        )

    def get_stage_runs_for_job(self, job_id: str) -> List[StageRunRecord]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT id, job_id, stage_name, input_json, output_json, status, created_at FROM stage_runs WHERE job_id = ? ORDER BY id ASC",
                (job_id,),
            ).fetchall()
            return [
                StageRunRecord(
                    id=r["id"],
                    job_id=r["job_id"],
                    stage_name=StageName(r["stage_name"]),
                    input_json=r["input_json"],
                    output_json=r["output_json"],
                    status=r["status"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def get_latest_stage_run(self, job_id: str, stage_name: StageName) -> Optional[StageRunRecord]:
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, job_id, stage_name, input_json, output_json, status, created_at
                FROM stage_runs
                WHERE job_id = ? AND stage_name = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (job_id, stage_name.value),
            ).fetchone()
            if not row:
                return None
            return StageRunRecord(
                id=row["id"],
                job_id=row["job_id"],
                stage_name=StageName(row["stage_name"]),
                input_json=row["input_json"],
                output_json=row["output_json"],
                status=row["status"],
                created_at=row["created_at"],
            )

    # --- Source Operations ---

    def save_source(self, source: StoredSource) -> None:
        """Store or update a ground-truth article source in SQLite."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sources (
                    source_id, job_id, url, domain, source_tier, is_allowlisted,
                    title, cleaned_text, text_hash, published_at, fetched_at,
                    syndication_cluster_id, is_syndicated, char_count, word_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source.source_id,
                    source.job_id,
                    source.url,
                    source.domain,
                    source.source_tier.value,
                    1 if source.is_allowlisted else 0,
                    source.title,
                    source.cleaned_text,
                    source.text_hash,
                    source.published_at,
                    source.fetched_at,
                    source.syndication_cluster_id,
                    1 if source.is_syndicated else 0,
                    source.char_count,
                    source.word_count,
                ),
            )
        logger.debug("Stored source %s (%s, %d words) for job %s", source.source_id, source.domain, source.word_count, source.job_id)

    def get_sources_for_job(self, job_id: str) -> List[StoredSource]:
        """Retrieve all stored sources for a job."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT source_id, job_id, url, domain, source_tier, is_allowlisted,
                       title, cleaned_text, text_hash, published_at, fetched_at,
                       syndication_cluster_id, is_syndicated, char_count, word_count
                FROM sources
                WHERE job_id = ?
                ORDER BY is_allowlisted DESC, source_tier ASC
                """,
                (job_id,),
            ).fetchall()
            return [
                StoredSource(
                    source_id=r["source_id"],
                    job_id=r["job_id"],
                    url=r["url"],
                    domain=r["domain"],
                    source_tier=SourceTier(r["source_tier"]),
                    is_allowlisted=bool(r["is_allowlisted"]),
                    title=r["title"],
                    cleaned_text=r["cleaned_text"],
                    text_hash=r["text_hash"],
                    published_at=r["published_at"],
                    fetched_at=r["fetched_at"],
                    syndication_cluster_id=r["syndication_cluster_id"],
                    is_syndicated=bool(r["is_syndicated"]),
                    char_count=r["char_count"],
                    word_count=r["word_count"],
                )
                for r in rows
            ]

    def get_source(self, source_id: str) -> Optional[StoredSource]:
        """Retrieve a specific stored source by ID."""
        with self.get_connection() as conn:
            r = conn.execute(
                """
                SELECT source_id, job_id, url, domain, source_tier, is_allowlisted,
                       title, cleaned_text, text_hash, published_at, fetched_at,
                       syndication_cluster_id, is_syndicated, char_count, word_count
                FROM sources
                WHERE source_id = ?
                """,
                (source_id,),
            ).fetchone()
            if not r:
                return None
            return StoredSource(
                source_id=r["source_id"],
                job_id=r["job_id"],
                url=r["url"],
                domain=r["domain"],
                source_tier=SourceTier(r["source_tier"]),
                is_allowlisted=bool(r["is_allowlisted"]),
                title=r["title"],
                cleaned_text=r["cleaned_text"],
                text_hash=r["text_hash"],
                published_at=r["published_at"],
                fetched_at=r["fetched_at"],
                syndication_cluster_id=r["syndication_cluster_id"],
                is_syndicated=bool(r["is_syndicated"]),
                char_count=r["char_count"],
                word_count=r["word_count"],
            )

    def get_allowlisted_sources_for_job(self, job_id: str) -> List[StoredSource]:
        """Retrieve only allowlisted sources capable of backing factual claims."""
        all_sources = self.get_sources_for_job(job_id)
        return [s for s in all_sources if s.is_allowlisted]

    def delete_sources_for_job(self, job_id: str) -> None:
        """Delete previously fetched sources (and cascaded facts) for a job before re-fetching."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM sources WHERE job_id = ?", (job_id,))

    def delete_facts_for_job(self, job_id: str) -> None:
        """Delete previously extracted facts for a job before re-running fact extraction."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM facts WHERE job_id = ?", (job_id,))

    def delete_conflicts_for_job(self, job_id: str) -> None:
        """Delete previously recorded conflicts for a job before re-running corroboration."""
        with self.get_connection() as conn:
            conn.execute("DELETE FROM conflicts WHERE job_id = ?", (job_id,))

    # --- Fact & Conflict Operations ---

    def save_fact(self, fact: ExtractedFact) -> None:
        """Store or update an extracted fact in SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        entities_json = json.dumps(fact.normalized_entities, ensure_ascii=False)
        corroborating_json = json.dumps(fact.corroborating_source_ids, ensure_ascii=False)

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO facts (
                    fact_id, job_id, claim, fact_type, normalized_entities_json,
                    normalized_value, source_id, evidence_quote, source_tier,
                    published_at, corroborating_sources_json, corroboration_status,
                    requires_attribution, attribution_outlet, is_hedged, is_temporal,
                    is_conflicted, discard_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fact.fact_id,
                    fact.job_id,
                    fact.claim,
                    fact.fact_type.value,
                    entities_json,
                    fact.normalized_value,
                    fact.source_id,
                    fact.evidence_quote,
                    fact.source_tier.value,
                    fact.published_at,
                    corroborating_json,
                    fact.corroboration_status.value,
                    1 if fact.requires_attribution else 0,
                    fact.attribution_outlet,
                    1 if fact.is_hedged else 0,
                    1 if fact.is_temporal else 0,
                    1 if fact.is_conflicted else 0,
                    fact.discard_reason,
                    now,
                ),
            )
        logger.debug("Stored fact %s for job %s: status=%s", fact.fact_id, fact.job_id, fact.corroboration_status.value)

    def save_facts(self, facts: List[ExtractedFact]) -> None:
        """Store multiple extracted facts in SQLite."""
        for fact in facts:
            self.save_fact(fact)

    def get_facts_for_job(self, job_id: str, include_discarded: bool = False) -> List[ExtractedFact]:
        """Retrieve extracted facts for a job."""
        with self.get_connection() as conn:
            query = """
                SELECT fact_id, job_id, claim, fact_type, normalized_entities_json,
                       normalized_value, source_id, evidence_quote, source_tier,
                       published_at, corroborating_sources_json, corroboration_status,
                       requires_attribution, attribution_outlet, is_hedged, is_temporal,
                       is_conflicted, discard_reason, created_at
                FROM facts
                WHERE job_id = ?
            """
            if not include_discarded:
                query += " AND discard_reason IS NULL"
            query += " ORDER BY corroboration_status ASC, fact_id ASC"

            rows = conn.execute(query, (job_id,)).fetchall()
            facts: List[ExtractedFact] = []
            for r in rows:
                try:
                    ents = json.loads(r["normalized_entities_json"])
                except Exception:
                    ents = []
                try:
                    corrobs = json.loads(r["corroborating_sources_json"])
                except Exception:
                    corrobs = []

                facts.append(
                    ExtractedFact(
                        fact_id=r["fact_id"],
                        job_id=r["job_id"],
                        claim=r["claim"],
                        fact_type=FactType(r["fact_type"]),
                        normalized_entities=ents,
                        normalized_value=r["normalized_value"],
                        source_id=r["source_id"],
                        evidence_quote=r["evidence_quote"],
                        source_tier=SourceTier(r["source_tier"]),
                        published_at=r["published_at"],
                        corroborating_source_ids=corrobs,
                        corroboration_status=CorroborationStatus(r["corroboration_status"]),
                        requires_attribution=bool(r["requires_attribution"]),
                        attribution_outlet=r["attribution_outlet"],
                        is_hedged=bool(r["is_hedged"]),
                        is_temporal=bool(r["is_temporal"]),
                        is_conflicted=bool(r["is_conflicted"]),
                        discard_reason=r["discard_reason"],
                    )
                )
            return facts

    def get_fact(self, fact_id: str) -> Optional[ExtractedFact]:
        """Retrieve a specific fact by ID."""
        with self.get_connection() as conn:
            r = conn.execute(
                """
                SELECT fact_id, job_id, claim, fact_type, normalized_entities_json,
                       normalized_value, source_id, evidence_quote, source_tier,
                       published_at, corroborating_sources_json, corroboration_status,
                       requires_attribution, attribution_outlet, is_hedged, is_temporal,
                       is_conflicted, discard_reason, created_at
                FROM facts
                WHERE fact_id = ?
                """,
                (fact_id,),
            ).fetchone()
            if not r:
                return None

            try:
                ents = json.loads(r["normalized_entities_json"])
            except Exception:
                ents = []
            try:
                corrobs = json.loads(r["corroborating_sources_json"])
            except Exception:
                corrobs = []

            return ExtractedFact(
                fact_id=r["fact_id"],
                job_id=r["job_id"],
                claim=r["claim"],
                fact_type=FactType(r["fact_type"]),
                normalized_entities=ents,
                normalized_value=r["normalized_value"],
                source_id=r["source_id"],
                evidence_quote=r["evidence_quote"],
                source_tier=SourceTier(r["source_tier"]),
                published_at=r["published_at"],
                corroborating_source_ids=corrobs,
                corroboration_status=CorroborationStatus(r["corroboration_status"]),
                requires_attribution=bool(r["requires_attribution"]),
                attribution_outlet=r["attribution_outlet"],
                is_hedged=bool(r["is_hedged"]),
                is_temporal=bool(r["is_temporal"]),
                is_conflicted=bool(r["is_conflicted"]),
                discard_reason=r["discard_reason"],
            )

    def save_conflict(self, conflict: ConflictRecord) -> None:
        """Store a detected fact conflict in SQLite."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO conflicts (
                    conflict_id, job_id, entity_or_topic, fact_ids_json,
                    conflicting_values_json, sources_json, resolved,
                    chosen_fact_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conflict.conflict_id,
                    conflict.job_id,
                    conflict.entity_or_topic,
                    json.dumps(conflict.fact_ids, ensure_ascii=False),
                    json.dumps(conflict.conflicting_values, ensure_ascii=False),
                    json.dumps(conflict.sources, ensure_ascii=False),
                    1 if conflict.resolved else 0,
                    conflict.chosen_fact_id,
                    conflict.created_at,
                ),
            )
        logger.info("Saved conflict %s for job %s (topic: %s)", conflict.conflict_id, conflict.job_id, conflict.entity_or_topic)

    def get_conflicts_for_job(self, job_id: str) -> List[ConflictRecord]:
        """Retrieve all conflict records for a job."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT conflict_id, job_id, entity_or_topic, fact_ids_json,
                       conflicting_values_json, sources_json, resolved,
                       chosen_fact_id, created_at
                FROM conflicts
                WHERE job_id = ?
                """,
                (job_id,),
            ).fetchall()
            conflicts: List[ConflictRecord] = []
            for r in rows:
                try:
                    fids = json.loads(r["fact_ids_json"])
                except Exception:
                    fids = []
                try:
                    vals = json.loads(r["conflicting_values_json"])
                except Exception:
                    vals = []
                try:
                    srcs = json.loads(r["sources_json"])
                except Exception:
                    srcs = []

                conflicts.append(
                    ConflictRecord(
                        conflict_id=r["conflict_id"],
                        job_id=r["job_id"],
                        entity_or_topic=r["entity_or_topic"],
                        fact_ids=fids,
                        conflicting_values=vals,
                        sources=srcs,
                        resolved=bool(r["resolved"]),
                        chosen_fact_id=r["chosen_fact_id"],
                        created_at=r["created_at"],
                    )
                )
            return conflicts

    def resolve_conflict(
        self,
        conflict_id: str,
        chosen_fact_id: str,
        job_id: Optional[str] = None,
    ) -> bool:
        """Resolve a conflict record by validating chosen_fact_id and restoring winning fact usability."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT job_id, fact_ids_json FROM conflicts WHERE conflict_id = ?",
                (conflict_id,),
            ).fetchone()
            if not row:
                return False
            if job_id and row["job_id"] != job_id:
                return False

            try:
                fact_ids = json.loads(row["fact_ids_json"])
            except Exception:
                fact_ids = []
            if fact_ids and chosen_fact_id not in fact_ids:
                return False

            fact_row = conn.execute(
                "SELECT source_tier, corroborating_sources_json FROM facts WHERE fact_id = ? AND job_id = ?",
                (chosen_fact_id, row["job_id"]),
            ).fetchone()
            if not fact_row:
                return False

            try:
                corrob_ids = json.loads(fact_row["corroborating_sources_json"] or "[]")
            except Exception:
                corrob_ids = []
            tier = SourceTier(fact_row["source_tier"])
            if tier == SourceTier.TIER_1 or len(corrob_ids) >= 2:
                restored_status = CorroborationStatus.VERIFIED.value
            elif tier == SourceTier.TIER_2:
                restored_status = CorroborationStatus.REPORTED.value
            else:
                restored_status = CorroborationStatus.UNVERIFIED.value

            cursor = conn.execute(
                """
                UPDATE conflicts
                SET resolved = 1, chosen_fact_id = ?
                WHERE conflict_id = ?
                """,
                (chosen_fact_id, conflict_id),
            )
            conn.execute(
                """
                UPDATE facts
                SET is_conflicted = 0, corroboration_status = ?
                WHERE fact_id = ? AND job_id = ?
                """,
                (restored_status, chosen_fact_id, row["job_id"]),
            )
            return cursor.rowcount > 0

    # --- Script Operations ---

    def save_script(self, script: GeneratedScript) -> None:
        """Store or update a generated script in SQLite."""
        beats_json = json.dumps([b.model_dump(mode="json") for b in script.beats], ensure_ascii=False)
        override_json = json.dumps(script.override_logs, ensure_ascii=False)

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scripts (
                    script_id, job_id, headline, beats_json, total_words,
                    estimated_duration_seconds, model_used, verifier_model_used,
                    lint_passed, all_supported, is_approved, approved_at,
                    override_logs_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    script.script_id,
                    script.job_id,
                    script.headline,
                    beats_json,
                    script.total_words,
                    script.estimated_duration_seconds,
                    script.model_used,
                    script.verifier_model_used,
                    1 if script.lint_passed else 0,
                    1 if script.all_supported else 0,
                    1 if script.is_approved else 0,
                    script.approved_at,
                    override_json,
                    script.created_at,
                ),
            )
        logger.debug("Saved script %s for job %s: approved=%s", script.script_id, script.job_id, script.is_approved)

    def get_script_for_job(self, job_id: str) -> Optional[GeneratedScript]:
        """Retrieve the latest script for a job."""
        with self.get_connection() as conn:
            r = conn.execute(
                """
                SELECT script_id, job_id, headline, beats_json, total_words,
                       estimated_duration_seconds, model_used, verifier_model_used,
                       lint_passed, all_supported, is_approved, approved_at,
                       override_logs_json, created_at
                FROM scripts
                WHERE job_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (job_id,),
            ).fetchone()
            if not r:
                return None

            try:
                raw_beats = json.loads(r["beats_json"])
                beats = [ScriptBeat.model_validate(b) for b in raw_beats]
            except Exception:
                beats = []

            try:
                overrides = json.loads(r["override_logs_json"])
            except Exception:
                overrides = []

            return GeneratedScript(
                script_id=r["script_id"],
                job_id=r["job_id"],
                headline=r["headline"],
                beats=beats,
                total_words=r["total_words"],
                estimated_duration_seconds=r["estimated_duration_seconds"],
                model_used=r["model_used"],
                verifier_model_used=r["verifier_model_used"],
                lint_passed=bool(r["lint_passed"]),
                all_supported=bool(r["all_supported"]),
                is_approved=bool(r["is_approved"]),
                approved_at=r["approved_at"],
                override_logs=overrides,
                created_at=r["created_at"],
            )

    def approve_script(self, job_id: str) -> bool:
        """Mark the script for a job as approved by human reviewer."""
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE scripts
                SET is_approved = 1, approved_at = ?
                WHERE job_id = ?
                """,
                (now, job_id),
            )
            return cursor.rowcount > 0

    def record_beat_override(
        self,
        job_id: str,
        beat_id: int,
        action: str,
        reason: str,
        edited_text: Optional[str] = None,
    ) -> Optional[GeneratedScript]:
        """Record an explicit human override on a script beat with provenance logging."""
        script = self.get_script_for_job(job_id)
        if not script:
            return None

        now = datetime.now(timezone.utc).isoformat()
        override_entry = {
            "timestamp": now,
            "beat_id": beat_id,
            "action": action,
            "reason": reason,
            "edited_text": edited_text,
        }

        for beat in script.beats:
            if beat.beat_id == beat_id:
                beat.human_override = True
                beat.human_override_reason = reason
                if action == "approve":
                    beat.verifier_verdict = VerificationVerdict.SUPPORTED
                    beat.lint_errors = []
                elif action == "edit" and edited_text and edited_text.strip():
                    beat.spoken_text = edited_text.strip()
                    beat.word_count = len(beat.spoken_text.split())
                    beat.estimated_duration_seconds = round(beat.word_count / 2.5, 1)
                    beat.verifier_verdict = VerificationVerdict.SUPPORTED
                    beat.lint_errors = []
                elif action == "reject":
                    beat.verifier_verdict = VerificationVerdict.CONTRADICTED
                    script.is_approved = False
                    script.approved_at = None

        script.override_logs.append(override_entry)
        script.total_words = sum(b.word_count for b in script.beats)
        script.estimated_duration_seconds = round(sum(b.estimated_duration_seconds for b in script.beats), 1)
        script.all_supported = all(
            b.verifier_verdict == VerificationVerdict.SUPPORTED or b.human_override
            for b in script.beats
        )
        script.lint_passed = all(len(b.lint_errors) == 0 or b.human_override for b in script.beats)
        self.save_script(script)
        logger.info("Recorded human override on beat %d for job %s: action=%s, reason=%s", beat_id, job_id, action, reason)
        return self.get_script_for_job(job_id)

    def save_media_assets(self, assets: List[MediaAsset], replace_all_for_job: bool = False) -> None:
        """Persist or update grounded media assets for a job."""
        if not assets:
            return

        now = datetime.now(timezone.utc).isoformat()
        job_id = assets[0].job_id
        with self.get_connection() as conn:
            if replace_all_for_job:
                conn.execute("DELETE FROM media_assets WHERE job_id = ?", (job_id,))
            for a in assets:
                if not replace_all_for_job:
                    # Remove existing asset for this job and beat to prevent duplicate rows
                    conn.execute(
                        "DELETE FROM media_assets WHERE job_id = ? AND beat_id = ?",
                        (a.job_id, a.beat_id),
                    )
                conn.execute(
                    """
                    INSERT INTO media_assets (
                        asset_id, job_id, beat_id, media_type, file_path,
                        source_provider, attribution, headline, caption_text,
                        start_ms, end_ms, duration_seconds, width, height, query_used, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        a.asset_id,
                        a.job_id,
                        a.beat_id,
                        a.media_type.value,
                        a.file_path,
                        a.source_provider,
                        a.attribution,
                        a.headline,
                        a.caption_text,
                        a.start_ms,
                        a.end_ms,
                        a.duration_seconds,
                        a.width,
                        a.height,
                        a.query_used,
                        now,
                    ),
                )
        logger.info("Saved %d media assets for job %s", len(assets), assets[0].job_id)

    def get_media_assets_for_job(self, job_id: str) -> List[MediaAsset]:
        """Retrieve all media assets associated with a job ordered by beat."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT asset_id, job_id, beat_id, media_type, file_path,
                       source_provider, attribution, headline, caption_text,
                       start_ms, end_ms, duration_seconds, width, height, query_used
                FROM media_assets
                WHERE job_id = ?
                ORDER BY beat_id ASC, created_at DESC
                """,
                (job_id,),
            ).fetchall()

            seen_beats = set()
            assets: List[MediaAsset] = []
            for r in rows:
                if r["beat_id"] in seen_beats:
                    continue
                seen_beats.add(r["beat_id"])
                assets.append(
                    MediaAsset(
                        asset_id=r["asset_id"],
                        job_id=r["job_id"],
                        beat_id=r["beat_id"],
                        media_type=MediaType(r["media_type"]),
                        file_path=r["file_path"],
                        source_provider=r["source_provider"],
                        attribution=r["attribution"],
                        headline=r["headline"],
                        caption_text=r["caption_text"],
                        start_ms=r["start_ms"],
                        end_ms=r["end_ms"],
                        duration_seconds=r["duration_seconds"],
                        width=r["width"],
                        height=r["height"],
                        query_used=r["query_used"],
                    )
                )
            return sorted(assets, key=lambda x: x.beat_id)

    def get_media_asset_for_beat(self, job_id: str, beat_id: int) -> Optional[MediaAsset]:
        """Retrieve media asset for a specific beat of a job."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT asset_id, job_id, beat_id, media_type, file_path,
                       source_provider, attribution, headline, caption_text,
                       start_ms, end_ms, duration_seconds, width, height, query_used
                FROM media_assets
                WHERE job_id = ? AND beat_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (job_id, beat_id),
            ).fetchone()

            if not row:
                return None

            return MediaAsset(
                asset_id=row["asset_id"],
                job_id=row["job_id"],
                beat_id=row["beat_id"],
                media_type=MediaType(row["media_type"]),
                file_path=row["file_path"],
                source_provider=row["source_provider"],
                attribution=row["attribution"],
                headline=row["headline"],
                caption_text=row["caption_text"],
                start_ms=row["start_ms"],
                end_ms=row["end_ms"],
                duration_seconds=row["duration_seconds"],
                width=row["width"],
                height=row["height"],
                query_used=row["query_used"],
            )

    # --- Stateless Serverless Snapshot Export / Restore ---

    def export_job_snapshot(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Serialize complete job DB state into a portable JSON-compatible dict."""
        with self.get_connection() as conn:
            job_row = conn.execute(
                "SELECT job_id, sport, status, created_at, updated_at, error_message FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if not job_row:
                return None

            stage_runs = [
                dict(r)
                for r in conn.execute(
                    "SELECT job_id, stage_name, input_json, output_json, status, created_at FROM stage_runs WHERE job_id = ? ORDER BY id ASC",
                    (job_id,),
                ).fetchall()
            ]
            sources = [
                dict(r)
                for r in conn.execute(
                    """SELECT source_id, job_id, url, domain, source_tier, is_allowlisted, title, cleaned_text,
                              text_hash, published_at, fetched_at, syndication_cluster_id, is_syndicated, char_count, word_count
                       FROM sources WHERE job_id = ?""",
                    (job_id,),
                ).fetchall()
            ]
            facts = [
                dict(r)
                for r in conn.execute(
                    """SELECT fact_id, job_id, claim, fact_type, normalized_entities_json, normalized_value, source_id,
                              evidence_quote, source_tier, published_at, corroborating_sources_json, corroboration_status,
                              requires_attribution, attribution_outlet, is_hedged, is_temporal, is_conflicted, discard_reason, created_at
                       FROM facts WHERE job_id = ?""",
                    (job_id,),
                ).fetchall()
            ]
            conflicts = [
                dict(r)
                for r in conn.execute(
                    """SELECT conflict_id, job_id, entity_or_topic, fact_ids_json, conflicting_values_json,
                              sources_json, resolved, chosen_fact_id, created_at
                       FROM conflicts WHERE job_id = ?""",
                    (job_id,),
                ).fetchall()
            ]
            scripts = [
                dict(r)
                for r in conn.execute(
                    """SELECT script_id, job_id, headline, beats_json, total_words, estimated_duration_seconds,
                              model_used, verifier_model_used, lint_passed, all_supported, is_approved, approved_at,
                              override_logs_json, created_at
                       FROM scripts WHERE job_id = ?""",
                    (job_id,),
                ).fetchall()
            ]
            media_assets = [
                dict(r)
                for r in conn.execute(
                    """SELECT asset_id, job_id, beat_id, media_type, file_path, source_provider, attribution,
                              headline, caption_text, start_ms, end_ms, duration_seconds, width, height, query_used, created_at
                       FROM media_assets WHERE job_id = ? ORDER BY beat_id ASC""",
                    (job_id,),
                ).fetchall()
            ]

        snap = {
            "version": 2,
            "job": dict(job_row),
            "stage_runs": stage_runs,
            "sources": sources,
            "facts": facts,
            "conflicts": conflicts,
            "scripts": scripts,
            "media_assets": media_assets,
        }
        snap["signature"] = compute_snapshot_hmac(snap)
        return snap

    def restore_job_snapshot(
        self,
        snapshot: Dict[str, Any],
        force: bool = False,
        verify_signature: bool = True,
    ) -> bool:
        """Verify HMAC signature & server invariants and restore a snapshot into SQLite."""
        job_data = snapshot.get("job")
        if not isinstance(job_data, dict) or not job_data.get("job_id"):
            raise ValueError("Invalid job snapshot payload: missing job.job_id")

        if verify_signature:
            provided_sig = str(snapshot.get("signature") or "").strip()
            if not provided_sig:
                raise PermissionError("Unsigned snapshot rejected: missing cryptographic signature")
            expected_sig = compute_snapshot_hmac(snapshot)
            if not hmac.compare_digest(provided_sig, expected_sig):
                raise PermissionError("Snapshot signature verification failed (tampered payload)")

        # Validate enums server-side so forged status/sport strings cannot enter SQLite
        try:
            SportType(str(job_data.get("sport", "")))
            JobStatus(str(job_data.get("status", "")))
        except ValueError as e:
            raise ValueError(f"Invalid snapshot job enum field: {e}") from e

        job_id = str(job_data["job_id"])
        snap_stages = snapshot.get("stage_runs", [])
        snap_updated = str(job_data.get("updated_at") or "")

        with self.get_connection() as conn:
            if not force:
                existing = conn.execute(
                    "SELECT updated_at FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if existing:
                    ex_count = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM stage_runs WHERE job_id = ?",
                        (job_id,),
                    ).fetchone()["cnt"]
                    if str(existing["updated_at"] or "") >= snap_updated and ex_count >= len(snap_stages):
                        return False

            # Clear existing child rows cleanly before inserting snapshot state
            for tbl in ("media_assets", "scripts", "conflicts", "facts", "sources", "stage_runs"):
                conn.execute(f"DELETE FROM {tbl} WHERE job_id = ?", (job_id,))

            conn.execute(
                """INSERT OR REPLACE INTO jobs (job_id, sport, status, created_at, updated_at, error_message)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    job_id,
                    job_data["sport"],
                    job_data["status"],
                    job_data["created_at"],
                    snap_updated or job_data["created_at"],
                    job_data.get("error_message"),
                ),
            )

            for sr in snap_stages:
                conn.execute(
                    """INSERT INTO stage_runs (job_id, stage_name, input_json, output_json, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        job_id,
                        sr["stage_name"],
                        sr["input_json"],
                        sr["output_json"],
                        sr["status"],
                        sr["created_at"],
                    ),
                )

            for src in snapshot.get("sources", []):
                conn.execute(
                    """INSERT OR REPLACE INTO sources (
                           source_id, job_id, url, domain, source_tier, is_allowlisted, title, cleaned_text,
                           text_hash, published_at, fetched_at, syndication_cluster_id, is_syndicated, char_count, word_count
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        src["source_id"], job_id, src["url"], src["domain"], src["source_tier"],
                        src.get("is_allowlisted", 1), src.get("title"), src["cleaned_text"], src["text_hash"],
                        src.get("published_at"), src["fetched_at"], src.get("syndication_cluster_id"),
                        src.get("is_syndicated", 0), src.get("char_count", 0), src.get("word_count", 0),
                    ),
                )

            for fct in snapshot.get("facts", []):
                conn.execute(
                    """INSERT OR REPLACE INTO facts (
                           fact_id, job_id, claim, fact_type, normalized_entities_json, normalized_value, source_id,
                           evidence_quote, source_tier, published_at, corroborating_sources_json, corroboration_status,
                           requires_attribution, attribution_outlet, is_hedged, is_temporal, is_conflicted, discard_reason, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        fct["fact_id"], job_id, fct["claim"], fct["fact_type"],
                        fct.get("normalized_entities_json", "[]"), fct.get("normalized_value"), fct["source_id"],
                        fct["evidence_quote"], fct["source_tier"], fct.get("published_at"),
                        fct.get("corroborating_sources_json", "[]"), fct["corroboration_status"],
                        fct.get("requires_attribution", 0), fct.get("attribution_outlet"),
                        fct.get("is_hedged", 0), fct.get("is_temporal", 0), fct.get("is_conflicted", 0),
                        fct.get("discard_reason"), fct["created_at"],
                    ),
                )

            for cfl in snapshot.get("conflicts", []):
                conn.execute(
                    """INSERT OR REPLACE INTO conflicts (
                           conflict_id, job_id, entity_or_topic, fact_ids_json, conflicting_values_json,
                           sources_json, resolved, chosen_fact_id, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        cfl["conflict_id"], job_id, cfl["entity_or_topic"], cfl["fact_ids_json"],
                        cfl["conflicting_values_json"], cfl["sources_json"], cfl.get("resolved", 0),
                        cfl.get("chosen_fact_id"), cfl["created_at"],
                    ),
                )

            for scr in snapshot.get("scripts", []):
                conn.execute(
                    """INSERT OR REPLACE INTO scripts (
                           script_id, job_id, headline, beats_json, total_words, estimated_duration_seconds,
                           model_used, verifier_model_used, lint_passed, all_supported, is_approved, approved_at,
                           override_logs_json, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        scr["script_id"], job_id, scr["headline"], scr["beats_json"], scr["total_words"],
                        scr["estimated_duration_seconds"], scr["model_used"], scr["verifier_model_used"],
                        scr["lint_passed"], scr["all_supported"], scr.get("is_approved", 0),
                        scr.get("approved_at"), scr.get("override_logs_json", "[]"), scr["created_at"],
                    ),
                )

            for ma in snapshot.get("media_assets", []):
                conn.execute(
                    """INSERT OR REPLACE INTO media_assets (
                           asset_id, job_id, beat_id, media_type, file_path, source_provider, attribution,
                           headline, caption_text, start_ms, end_ms, duration_seconds, width, height, query_used, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        ma["asset_id"], job_id, ma["beat_id"], ma["media_type"], ma["file_path"],
                        ma["source_provider"], ma.get("attribution"), ma["headline"], ma["caption_text"],
                        ma["start_ms"], ma["end_ms"], ma["duration_seconds"],
                        ma.get("width", 1080), ma.get("height", 1920), ma.get("query_used"), ma["created_at"],
                    ),
                )

        logger.info("Restored job snapshot for %s (%d stages)", job_id, len(snap_stages))
        return True

    # --- Autonomous Insights, Rights, Publish History, Analytics & Historical Data ---

    def save_insights(self, job_id: str, insight_rows: List[Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute("DELETE FROM insights WHERE job_id = ?", (job_id,))
            for row in insight_rows:
                conn.execute(
                    """INSERT OR REPLACE INTO insights (
                           insight_id, job_id, insight_type, headline, summary, surprise_score,
                           provenance_json, metrics_json, selected_format, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        row["insight_id"],
                        job_id,
                        row["insight_type"],
                        row["headline"],
                        row["summary"],
                        float(row.get("surprise_score", 0.0)),
                        json.dumps(row.get("provenance", {})),
                        json.dumps(row.get("metrics", {})),
                        row.get("selected_format"),
                        row.get("created_at", now),
                    ),
                )

    def get_insights_for_job(self, job_id: str) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM insights WHERE job_id = ? ORDER BY surprise_score DESC",
                (job_id,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["provenance"] = json.loads(d.pop("provenance_json", "{}") or "{}")
            d["metrics"] = json.loads(d.pop("metrics_json", "{}") or "{}")
            out.append(d)
        return out

    def save_rights_records(self, job_id: str, records: List[Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute("DELETE FROM rights_ledger WHERE job_id = ?", (job_id,))
            for rec in records:
                conn.execute(
                    """INSERT OR REPLACE INTO rights_ledger (
                           rights_id, asset_id, job_id, source_url, provider, license_spdx,
                           commercial_allowed, attribution_required, attribution_text,
                           share_alike, depicts_identifiable_person, created_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rec["rights_id"],
                        rec["asset_id"],
                        job_id,
                        rec["source_url"],
                        rec["provider"],
                        rec["license_spdx"],
                        1 if rec.get("commercial_allowed") else 0,
                        1 if rec.get("attribution_required", True) else 0,
                        rec.get("attribution_text"),
                        1 if rec.get("share_alike") else 0,
                        1 if rec.get("depicts_identifiable_person") else 0,
                        rec.get("created_at", now),
                    ),
                )

    def get_rights_for_job(self, job_id: str) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM rights_ledger WHERE job_id = ? ORDER BY rights_id ASC",
                (job_id,),
            ).fetchall()
        return [
            {
                **dict(r),
                "commercial_allowed": bool(r["commercial_allowed"]),
                "attribution_required": bool(r["attribution_required"]),
                "share_alike": bool(r["share_alike"]),
                "depicts_identifiable_person": bool(r["depicts_identifiable_person"]),
            }
            for r in rows
        ]

    def record_publish_history(self, entry: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO publish_history (
                       job_id, sport, format_id, headline, script_text, entities_json,
                       insight_type, decision, reason, contains_synthetic_media,
                       youtube_video_id, published_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry["job_id"],
                    entry["sport"],
                    entry.get("format_id", "stat_deep_dive"),
                    entry["headline"],
                    entry.get("script_text", ""),
                    json.dumps(entry.get("entities", [])),
                    entry.get("insight_type"),
                    entry["decision"],
                    entry.get("reason"),
                    1 if entry.get("contains_synthetic_media", True) else 0,
                    entry.get("youtube_video_id"),
                    entry.get("published_at", now),
                ),
            )

    def list_recent_publishes(self, days: int = 60, decisions: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        from datetime import timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM publish_history WHERE published_at >= ? ORDER BY published_at DESC",
                (cutoff,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        allowed = set(decisions) if decisions else None
        for r in rows:
            if allowed and r["decision"] not in allowed:
                continue
            d = dict(r)
            d["entities"] = json.loads(d.pop("entities_json", "[]") or "[]")
            d["contains_synthetic_media"] = bool(d["contains_synthetic_media"])
            out.append(d)
        return out

    def count_publishes_since(self, since_iso: str) -> int:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM publish_history WHERE decision = 'publish' AND published_at >= ?",
                (since_iso,),
            ).fetchone()
        return int(row["cnt"] if row else 0)

    def save_analytics_snapshot(self, metrics: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            conn.execute(
                """INSERT INTO analytics_snapshots (
                       video_id, job_id, sport, format_id, insight_type,
                       views, avg_view_percentage, ctr, subscribers_gained, captured_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    metrics["video_id"],
                    metrics["job_id"],
                    metrics["sport"],
                    metrics["format_id"],
                    metrics.get("insight_type"),
                    int(metrics.get("views", 0)),
                    float(metrics.get("avg_view_percentage", 0.0)),
                    float(metrics.get("ctr", 0.0)),
                    int(metrics.get("subscribers_gained", 0)),
                    metrics.get("captured_at", now),
                ),
            )

    def get_format_performance(self, sport: Optional[str] = None) -> Dict[str, Dict[str, float]]:
        with self.get_connection() as conn:
            if sport:
                rows = conn.execute(
                    """SELECT format_id, COUNT(*) AS samples, AVG(avg_view_percentage) AS avg_ret,
                              AVG(ctr) AS avg_ctr, SUM(views) AS total_views,
                              SUM(subscribers_gained) AS total_subs
                       FROM analytics_snapshots WHERE sport = ? GROUP BY format_id""",
                    (sport,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT format_id, COUNT(*) AS samples, AVG(avg_view_percentage) AS avg_ret,
                              AVG(ctr) AS avg_ctr, SUM(views) AS total_views,
                              SUM(subscribers_gained) AS total_subs
                       FROM analytics_snapshots GROUP BY format_id""",
                ).fetchall()
        return {
            r["format_id"]: {
                "samples": float(r["samples"]),
                "avg_view_percentage": round(float(r["avg_ret"] or 0.0), 2),
                "ctr": round(float(r["avg_ctr"] or 0.0), 4),
                "total_views": float(r["total_views"] or 0),
                "subscribers_gained": float(r["total_subs"] or 0),
            }
            for r in rows
        }

    def upsert_historical_matches(self, records: List[Dict[str, Any]]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self.get_connection() as conn:
            for rec in records:
                conn.execute(
                    """INSERT OR REPLACE INTO historical_matches (
                           record_key, sport, competition, match_date,
                           team_or_player_1, team_or_player_2, winner,
                           payload_json, source_dataset, updated_at
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rec["record_key"],
                        rec["sport"],
                        rec["competition"],
                        rec["match_date"],
                        rec["team_or_player_1"],
                        rec.get("team_or_player_2"),
                        rec.get("winner"),
                        json.dumps(rec.get("payload", {})),
                        rec["source_dataset"],
                        rec.get("updated_at", now),
                    ),
                )
        return len(records)

    def query_historical_matches(
        self,
        sport: str,
        entity: Optional[str] = None,
        competition: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM historical_matches WHERE sport = ?"
        params: List[Any] = [sport]
        if competition:
            query += " AND LOWER(competition) = LOWER(?)"
            params.append(competition)
        if entity:
            query += " AND (LOWER(team_or_player_1) LIKE LOWER(?) OR LOWER(COALESCE(team_or_player_2, '')) LIKE LOWER(?))"
            like = f"%{entity}%"
            params.extend([like, like])
        query += " ORDER BY match_date DESC LIMIT ?"
        params.append(limit)
        with self.get_connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
            out.append(d)
        return out






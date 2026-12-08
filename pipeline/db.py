from contextlib import contextmanager
from datetime import datetime, timezone
import json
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
"""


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

        return {
            "version": 1,
            "job": dict(job_row),
            "stage_runs": stage_runs,
            "sources": sources,
            "facts": facts,
            "conflicts": conflicts,
            "scripts": scripts,
            "media_assets": media_assets,
        }

    def restore_job_snapshot(self, snapshot: Dict[str, Any], force: bool = False) -> bool:
        """Restore a serialized job snapshot into SQLite idempotently. Returns True if applied."""
        job_data = snapshot.get("job")
        if not isinstance(job_data, dict) or not job_data.get("job_id"):
            raise ValueError("Invalid job snapshot payload: missing job.job_id")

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





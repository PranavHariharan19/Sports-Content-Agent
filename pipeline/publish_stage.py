"""Milestone 10 MP4 Publishing & Grounded Metadata Stage (Offline / No OAuth).

Copies the Checkpoint-3 approved 1080x1920 MP4 directly into the `published/`
directory with a clean slugged filename, builds a longer, engaging, strictly
grounded description alongside relevant sport/entity/story tags, saves companion
metadata.json in `renders_dir/{job_id}/`, and transitions the job to PUBLISHED.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Dict, List, Optional, Tuple

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.sport_detector import infer_sport_from_signals
from pipeline.state_machine import PipelineStateMachine
from schemas.common import CorroborationStatus, JobStatus, SportType, StageName
from schemas.facts import ExtractedFact
from schemas.publish import PublishMetadata, PublishResult
from schemas.render import RenderResult
from schemas.script import BeatType

logger = get_logger(__name__)

ELIGIBLE_PUBLISH_STATUSES = {
    JobStatus.VIDEO_APPROVED,
    JobStatus.POLICY_CLEARED,
    JobStatus.PUBLISHED,
}

# Competition, format, and team nickname enrichments when detected in story context
_CONTEXT_TAG_RULES: List[Tuple[re.Pattern, List[str]]] = [
    (re.compile(r"\b(?:test match|test series|two-test|three-test|four-test|five-test)\b", re.I), ["Test Cricket"]),
    (re.compile(r"\b(?:world test championship|wtc)\b", re.I), ["World Test Championship", "WTC"]),
    (re.compile(r"\b(?:t20i?|twenty20)\b", re.I), ["T20 Cricket"]),
    (re.compile(r"\b(?:odi|one-day)\b", re.I), ["ODI Cricket"]),
    (re.compile(r"\bipl\b", re.I), ["IPL"]),
    (re.compile(r"\bpremier league\b", re.I), ["Premier League", "EPL"]),
    (re.compile(r"\bchampions league\b", re.I), ["Champions League", "UCL"]),
    (re.compile(r"\bnations league\b", re.I), ["Nations League", "UEFA Nations League"]),
    (re.compile(r"\bla liga\b", re.I), ["La Liga"]),
    (re.compile(r"\bworld cup\b", re.I), ["World Cup"]),
    (re.compile(r"\bgrand prix\b", re.I), ["Grand Prix"]),
    (re.compile(r"\bnew zealand\b", re.I), ["Black Caps", "New Zealand Cricket"]),
    (re.compile(r"\bindia\b", re.I), ["Team India", "Indian Cricket"]),
    (re.compile(r"\bengland\b", re.I), ["England"]),
    (re.compile(r"\baustralia\b", re.I), ["Australia"]),
]

_STOP_ENTITY_TOKENS = {
    "test", "series", "match", "final", "day", "draw", "rain", "weather",
    "second", "first", "third", "win", "loss", "game", "games", "season",
    "points", "goal", "goals", "run", "runs", "minute", "minutes", "city",
    "today", "yesterday", "sunday", "monday", "tuesday", "wednesday",
    "thursday", "friday", "saturday",
}


def _truncate_title(headline: str, max_len: int = 100) -> str:
    clean = " ".join((headline or "Sports Short").split()).strip()
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or "sports-short"


def _to_hashtag(phrase: str) -> Optional[str]:
    tokens = re.findall(r"[A-Za-z0-9]+", phrase or "")
    if not tokens:
        return None
    body = "".join(t.upper() if (t.isupper() and len(t) <= 4) else t.capitalize() for t in tokens)
    if len(body) < 2 or body.lower() in _STOP_ENTITY_TOKENS:
        return None
    return f"#{body}"


class PublishPipelineStage:
    """Orchestrates Milestone 10 MP4 storage into published/ and rich metadata generation."""

    def __init__(
        self,
        db: DatabaseManager,
        state_machine: Optional[PipelineStateMachine] = None,
        renders_dir: str = "data/renders",
        published_dir: str = "published",
    ):
        self.db = db
        self.state_machine = state_machine or PipelineStateMachine(db)
        self.renders_dir = Path(renders_dir)
        self.published_dir = Path(published_dir)

    def _resolve_render_result(self, job_id: str) -> RenderResult:
        latest_render = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.RENDER)
        if not latest_render or latest_render.status != "COMPLETED":
            raise ValueError(f"No completed video render found for job {job_id}")
        result = RenderResult(**json.loads(latest_render.output_json))
        if not Path(result.video_path).exists():
            raise ValueError(f"Rendered video file missing on disk: {result.video_path}")
        return result

    def _extract_relevant_tags_and_hashtags(
        self,
        effective_sport: SportType,
        headline: str,
        spoken_text: str,
        facts: List[ExtractedFact],
    ) -> Tuple[List[str], List[str]]:
        """Derive relevant story-specific keyword tags and hashtags."""
        combined = f"{headline} {spoken_text} " + " ".join(f.claim for f in facts)
        tags: List[str] = []
        seen_lower = set()

        def add_tag(val: str) -> None:
            clean = " ".join((val or "").split()).strip()
            if not clean or len(clean) < 2:
                return
            key = clean.lower()
            if key in _STOP_ENTITY_TOKENS or key in seen_lower:
                return
            seen_lower.add(key)
            tags.append(clean)

        # 1. Grounded entities from verified facts (players, teams, venues, competitions)
        entity_candidates: List[str] = []
        for fact in facts:
            for ent in fact.normalized_entities:
                cleaned = ent.strip()
                if cleaned and cleaned.lower() not in _STOP_ENTITY_TOKENS:
                    add_tag(cleaned)
                    if cleaned not in entity_candidates:
                        entity_candidates.append(cleaned)

        # 2. Matchup tag when 2 distinct entities are involved (e.g. India vs New Zealand)
        if len(entity_candidates) >= 2:
            t1, t2 = entity_candidates[0], entity_candidates[1]
            if len(t1.split()) <= 3 and len(t2.split()) <= 3:
                add_tag(f"{t1} vs {t2}")

        # 3. Context-matched competition / format / nickname tags
        for pattern, ctx_tags in _CONTEXT_TAG_RULES:
            if pattern.search(combined):
                for ct in ctx_tags:
                    add_tag(ct)

        # 4. Effective sport tags (never hardcoded to stale job.sport if content is another sport)
        if effective_sport == SportType.CRICKET:
            for st in ("Cricket", "Cricket News", "Cricket Highlights", "Shorts"):
                add_tag(st)
        elif effective_sport == SportType.F1:
            for st in ("Formula 1", "F1", "F1 News", "Motorsport", "Shorts"):
                add_tag(st)
        else:
            for st in ("Football", "Soccer", "Football News", "Football Highlights", "Shorts"):
                add_tag(st)

        # Derive clean hashtags: always preserve #Shorts + effective sport tag alongside top story tags
        sport_primary_tag = {
            SportType.CRICKET: "#Cricket",
            SportType.F1: "#F1",
            SportType.FOOTBALL: "#Football",
        }.get(effective_sport, "#Sports")

        hashtags: List[str] = []
        seen_hash = set()
        for seed in ("#Shorts", sport_primary_tag):
            hashtags.append(seed)
            seen_hash.add(seed.lower())

        for t in tags:
            ht = _to_hashtag(t)
            if ht and ht.lower() not in seen_hash:
                seen_hash.add(ht.lower())
                hashtags.append(ht)
            if len(hashtags) >= 12:
                break

        return tags[:16], hashtags[:12]

    def build_metadata(
        self,
        job_id: str,
        title_override: Optional[str] = None,
        description_override: Optional[str] = None,
        tags_override: Optional[List[str]] = None,
        hashtags_override: Optional[List[str]] = None,
    ) -> PublishMetadata:
        """Build grounded Shorts title, longer detailed description, and relevant tags."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        script = self.db.get_script_for_job(job_id)
        if not script:
            raise ValueError(f"No script found for job {job_id}")

        sources = self.db.get_sources_for_job(job_id)
        facts = self.db.get_facts_for_job(job_id)
        usable_facts = [
            f for f in facts
            if f.corroboration_status in (CorroborationStatus.VERIFIED, CorroborationStatus.REPORTED)
        ] or facts
        assets = self.db.get_media_assets_for_job(job_id)

        full_spoken = " ".join(
            b.spoken_text.strip()
            for b in script.beats
            if b.spoken_text.strip() and b.beat_type != BeatType.CTA
        )
        inferred_sport = infer_sport_from_signals(
            urls=[s.url for s in sources],
            texts=[script.headline, full_spoken, *(f.claim for f in usable_facts)],
        )
        effective_sport = inferred_sport or job.sport

        source_credits: List[str] = []
        seen_urls = set()
        for src in sources:
            if src.url and src.url not in seen_urls:
                seen_urls.add(src.url)
                source_credits.append(f"{src.domain} ({src.source_tier.value}): {src.url}")

        media_credits: List[str] = []
        seen_attr = set()
        for asset in assets:
            if asset.attribution and asset.attribution not in seen_attr:
                seen_attr.add(asset.attribution)
                media_credits.append(f"Beat #{asset.beat_id}: {asset.attribution}")

        auto_tags, auto_hashtags = self._extract_relevant_tags_and_hashtags(
            effective_sport=effective_sport,
            headline=script.headline,
            spoken_text=full_spoken,
            facts=usable_facts,
        )

        tags = (
            [t.strip() for t in tags_override if t and t.strip()]
            if tags_override is not None
            else auto_tags
        )
        hashtags = (
            [t.strip() if t.strip().startswith("#") else f"#{t.strip()}" for t in hashtags_override if t and t.strip()]
            if hashtags_override is not None
            else auto_hashtags
        )
        title = _truncate_title(title_override if title_override and title_override.strip() else script.headline)

        override_count = len(script.override_logs or [])
        audit_summary = (
            f"Sport: {effective_sport.value} | Beats: {len(script.beats)} | Words: {script.total_words} | "
            f"All Supported: {script.all_supported} | Lint Passed: {script.lint_passed} | "
            f"Human Overrides Logged: {override_count}"
        )

        if description_override is not None and description_override.strip():
            description = description_override.strip()
        else:
            # Build a rich, engaging description from approved script, highlights, and hashtags
            highlights: List[str] = []
            seen_claims = set()
            for f in usable_facts:
                c = " ".join((f.claim or "").split()).strip()
                if c and c.lower() not in seen_claims:
                    seen_claims.add(c.lower())
                    highlights.append(f"• {c}")
                if len(highlights) >= 6:
                    break

            parts: List[str] = [
                script.headline.strip(),
                "",
                full_spoken,
                "",
            ]
            if highlights:
                parts.append("Key Highlights:")
                parts.extend(highlights)
                parts.append("")
            if hashtags:
                parts.append(" ".join(hashtags))

            description = "\n".join(parts).strip()

        return PublishMetadata(
            job_id=job_id,
            effective_sport=effective_sport.value,
            title=title,
            description=description,
            tags=tags,
            hashtags=hashtags,
            source_credits=source_credits,
            media_credits=media_credits,
            audit_summary=audit_summary,
        )

    def publish_job(
        self,
        job_id: str,
        title_override: Optional[str] = None,
        description_override: Optional[str] = None,
        tags_override: Optional[List[str]] = None,
        hashtags_override: Optional[List[str]] = None,
    ) -> PublishResult:
        """Save the final approved MP4 into `published/`, store metadata JSON, and mark PUBLISHED."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        if job.status not in ELIGIBLE_PUBLISH_STATUSES:
            raise ValueError(
                f"Job {job_id} must be in VIDEO_APPROVED status before publishing (current: {job.status.value})"
            )

        render_result = self._resolve_render_result(job_id)
        metadata = self.build_metadata(
            job_id=job_id,
            title_override=title_override,
            description_override=description_override,
            tags_override=tags_override,
            hashtags_override=hashtags_override,
        )

        self.published_dir.mkdir(parents=True, exist_ok=True)
        slug = _slugify(metadata.title)
        mp4_filename = f"{slug}_{job_id[:8]}.mp4"
        mp4_dest = self.published_dir / mp4_filename
        shutil.copy2(render_result.video_path, mp4_dest)
        mp4_size_bytes = mp4_dest.stat().st_size

        job_render_dir = self.renders_dir / job_id
        job_render_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = job_render_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(metadata.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        published_at = datetime.now(timezone.utc).isoformat()
        result = PublishResult(
            job_id=job_id,
            mp4_path=str(mp4_dest),
            mp4_filename=mp4_filename,
            mp4_size_bytes=mp4_size_bytes,
            metadata_path=str(metadata_path),
            metadata=metadata,
            published_at=published_at,
        )

        if job.status == JobStatus.PUBLISHED:
            self.db.record_stage_run(
                job_id=job_id,
                stage_name=StageName.PUBLISH,
                input_data={"mode": "published_mp4", "title": metadata.title},
                output_data=result.model_dump(mode="json"),
                status="COMPLETED",
            )
        else:
            self.state_machine.record_stage_execution(
                job_id=job_id,
                stage_name=StageName.PUBLISH,
                input_data={"mode": "published_mp4", "title": metadata.title},
                output_data=result.model_dump(mode="json"),
                success=True,
                allow_rerun=True,
            )

        logger.info(
            "Milestone 10 MP4 saved for job %s -> %s (%d bytes, %d tags)",
            job_id,
            mp4_dest,
            mp4_size_bytes,
            len(metadata.tags),
        )
        return result

    def get_publish_result(self, job_id: str) -> Optional[PublishResult]:
        """Retrieve latest completed PublishResult for a job, if any."""
        latest_pub = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.PUBLISH)
        if not latest_pub or latest_pub.status != "COMPLETED":
            return None
        return PublishResult(**json.loads(latest_pub.output_json))

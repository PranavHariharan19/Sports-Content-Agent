"""Media Grounding Pipeline Stage (Section 9).

Coordinates visual asset retrieval across open providers (Wikimedia, Pexels, Pixabay)
and bespoke 1080x1920 PIL stat cards/graphics grounded in verified facts.
"""
import asyncio
import base64
import io
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Set
import uuid
from PIL import Image

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.media.card_generator import MediaCardGenerator
from pipeline.media.chart_generator import DataVisualGenerator
from pipeline.media.fetcher import MediaFetcher
from pipeline.media.rights_ledger import RightsLedgerManager
from pipeline.sport_detector import resolve_effective_sport
from pipeline.state_machine import PipelineStateMachine
from schemas.common import FactType, JobStatus, StageName
from schemas.config import is_serverless_env
from schemas.facts import ExtractedFact
from schemas.insights import FormatId, InsightCard, InsightType
from schemas.media import MediaAsset, MediaStageResult, MediaType
from schemas.script import BeatType, GeneratedScript, ScriptBeat
from schemas.voice import VoiceStageResult

logger = get_logger(__name__)


STOP_WORDS = {
    "did", "what", "when", "where", "why", "how", "who", "which",
    "is", "are", "was", "were", "can", "could", "would", "should",
    "the", "this", "that", "these", "those", "there", "here",
    "according", "despite", "after", "before", "while", "with", "without",
    "from", "into", "over", "under", "first", "second", "third", "fourth",
    "last", "next", "every", "some", "many", "more", "most",
    "just", "also", "even", "only", "in", "on", "at", "to", "for", "of", "by", "an", "a", "and", "or", "but", "not", "it", "its", "as"
}

COUNTRIES_AND_NATIONS = {
    "england", "spain", "france", "germany", "italy", "portugal", "brazil", "argentina",
    "netherlands", "belgium", "croatia", "uruguay", "colombia", "mexico", "usa", "united states",
    "india", "australia", "new zealand", "pakistan", "south africa", "sri lanka", "west indies",
    "bangladesh", "afghanistan", "ireland", "zimbabwe", "scotland", "wales", "japan", "south korea",
    "morocco", "senegal", "nigeria", "canada", "switzerland", "denmark", "sweden", "norway", "austria",
}

KNOWN_CLUBS_AND_TEAMS = {
    "real madrid", "barcelona", "manchester city", "manchester united", "arsenal", "liverpool",
    "chelsea", "tottenham", "bayern munich", "psg", "paris saint-germain", "paris saint germain",
    "inter milan", "ac milan", "juventus", "atletico madrid", "borussia dortmund",
    "newcastle united", "aston villa", "west ham", "black caps", "mumbai indians",
    "csk", "rcb", "kkr", "red bull", "red bull racing", "ferrari", "mclaren", "mercedes",
    "aston martin", "williams", "alpine", "haas", "sauber",
}

NON_PERSON_PHRASES = COUNTRIES_AND_NATIONS | KNOWN_CLUBS_AND_TEAMS | {
    "nations league", "uefa nations", "world cup", "premier league",
    "champions league", "europa league", "grand prix", "formula one",
    "fa cup", "efl cup", "carabao cup", "super bowl", "grand slam", "boxing day",
    "test series", "test match", "first test", "second test", "final day",
    "first half", "second half", "extra time", "injury time",
    "penalty spot", "penalty kick", "red card", "yellow card",
    "pit stop", "safety car", "wanda metropolitano", "silverstone circuit",
    "hagley oval", "london stadium", "united kingdom", "saudi arabia",
    "hong kong", "czech republic", "ivory coast", "new york", "los angeles",
    "abu dhabi", "las vegas", "monte carlo", "notts county",
    "sheffield united", "sheffield wednesday", "crystal palace",
    "real sociedad", "athletic bilbao", "bayer leverkusen",
}

VENUE_SUFFIXES = (
    "stadium", "metropolitano", "arena", "circuit", "track",
    "ground", "park", "oval", "field", "course",
)

NON_PERSON_LAST_WORDS = {
    "fc", "afc", "sc", "united", "city", "county", "town", "rovers",
    "wanderers", "albion", "hotspur", "royals", "capitals", "knights",
    "indians", "giants", "cup", "trophy", "league", "series", "gp",
}

VENUE_PATTERN = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Stadium|Metropolitano|Arena|Circuit|Track|Ground|Park|Oval|Field|Course))\b"
)


class MediaPipelineStage:
    """Orchestrates media retrieval and PIL graphic generation for each script beat."""

    def __init__(
        self,
        db: DatabaseManager,
        state_machine: Optional[PipelineStateMachine] = None,
        fetcher: Optional[MediaFetcher] = None,
        card_generator: Optional[MediaCardGenerator] = None,
        assets_dir: str = "data/assets",
    ):
        self.db = db
        self.state_machine = state_machine or PipelineStateMachine(db)
        self.fetcher = fetcher or MediaFetcher()
        self.card_generator = card_generator or MediaCardGenerator()
        self.chart_generator = DataVisualGenerator()
        self.rights_manager = RightsLedgerManager(db)
        self.assets_dir = Path(assets_dir)

    async def process_media_for_job(self, job_id: str, data_first: bool = False) -> MediaStageResult:
        """Ground and generate 1080x1920 vertical visual assets for all beats in the approved script."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        if job.status not in (
            JobStatus.SCRIPT_APPROVED,
            JobStatus.MEDIA_READY,
            JobStatus.RENDERED,
        ):
            raise ValueError(f"Job {job_id} must be in SCRIPT_APPROVED status (current: {job.status.value})")

        script = self.db.get_script_for_job(job_id)
        if not script or not script.beats:
            raise ValueError(f"No script beats found for job {job_id}")

        facts = self.db.get_facts_for_job(job_id)
        facts_by_id: Dict[str, ExtractedFact] = {f.fact_id: f for f in facts}
        effective_sport = self._get_effective_sport(job_id, job.sport, script, facts)

        # 1. Retrieve beat timings from Voice stage run if available
        beat_timings = self._get_beat_timings(job_id, script)

        job_assets_dir = self.assets_dir / job_id
        job_assets_dir.mkdir(parents=True, exist_ok=True)
        current_beat_ids = {b.beat_id for b in script.beats}
        for stale_file in job_assets_dir.glob("beat_*.jpg"):
            m = re.match(r"beat_(\d+)\.jpg$", stale_file.name)
            if m and int(m.group(1)) not in current_beat_ids:
                stale_file.unlink(missing_ok=True)

        assets: List[MediaAsset] = []
        rights_items: List[dict] = []
        providers_used = set()
        used_attributions: Set[str] = set()
        stage_start = time.monotonic()
        network_budget = 18.0 if is_serverless_env() else 35.0
        beat_timeout = 7.5 if is_serverless_env() else 15.0

        # Check for computed InsightCards from the Insight Engine
        saved_insights = self.db.get_insights_for_job(job_id)
        top_insight: Optional[InsightCard] = None
        if saved_insights:
            try:
                raw_ins = saved_insights[0]
                top_insight = InsightCard(
                    insight_id=raw_ins["insight_id"],
                    job_id=job_id,
                    insight_type=InsightType(raw_ins["insight_type"]),
                    headline=raw_ins["headline"],
                    summary=raw_ins["summary"],
                    surprise_score=float(raw_ins.get("surprise_score", 0.0)),
                    recommended_format=FormatId(raw_ins.get("selected_format") or "stat_deep_dive"),
                    provenance=raw_ins.get("provenance", {}),
                    metrics=raw_ins.get("metrics", {}),
                )
            except Exception:
                top_insight = None

        # 2. Process visual asset for each beat
        for beat in script.beats:
            timing = beat_timings.get(
                beat.beat_id,
                {
                    "start_ms": int((beat.beat_id - 1) * 7000),
                    "end_ms": int(beat.beat_id * 7000),
                    "duration_seconds": beat.estimated_duration_seconds or 7.0,
                },
            )

            asset_file = job_assets_dir / f"beat_{beat.beat_id}.jpg"
            cited_facts = [facts_by_id[fid] for fid in beat.cited_fact_ids if fid in facts_by_id]

            # Decide asset type: CTA Card vs First-Party Data Graphic vs Stat Card vs Photo
            is_stat_beat = self._is_stat_beat(beat, cited_facts)
            use_chart_graphic = bool(
                top_insight
                and beat.beat_type != BeatType.CTA
                and (data_first or beat.beat_id == 1 or is_stat_beat)
            )
            self.fetcher.last_asset_rights = None

            if beat.beat_type == BeatType.CTA:
                asset = self._create_cta_card_asset(
                    job_id=job_id,
                    beat=beat,
                    headline=script.headline,
                    sport=effective_sport,
                    timing=timing,
                    output_path=asset_file,
                )
            elif use_chart_graphic and top_insight is not None:
                visual_mode = str(top_insight.metrics.get("chart_type") or "bar_comparison")
                mode_map = {
                    "bar_comparison": "chart_bar",
                    "timeline": "chart_timeline",
                    "tactical_diagram": "diagram_tactical",
                    "scorecard_table": "scorecard_table",
                    "split_comparison": "split_comparison",
                }
                self.chart_generator.render_for_insight(
                    card=top_insight,
                    visual_mode=mode_map.get(visual_mode, "chart_bar"),
                    output_path=asset_file,
                    beat_text=beat.spoken_text,
                    sport=effective_sport.value,
                )
                asset = MediaAsset(
                    asset_id=f"vis_{job_id}_b{beat.beat_id}_{uuid.uuid4().hex[:6]}",
                    job_id=job_id,
                    beat_id=beat.beat_id,
                    media_type=MediaType.STAT_CARD,
                    file_path=str(asset_file),
                    source_provider="first_party_chart",
                    attribution=f"Data Graphic: {top_insight.headline}",
                    headline=top_insight.headline[:80],
                    caption_text=beat.spoken_text,
                    start_ms=int(timing["start_ms"]),
                    end_ms=int(timing["end_ms"]),
                    duration_seconds=round(float(timing["duration_seconds"]), 2),
                    query_used=f"chart:{top_insight.insight_type.value}",
                    thumbnail_data_url=self.build_thumbnail_data_url(asset_file),
                )
            elif is_stat_beat or (time.monotonic() - stage_start > network_budget):
                # Generate PIL Stat Card (or graceful fallback if network searches exceed serverless budget)
                asset = self._create_stat_card_asset(
                    job_id=job_id,
                    beat=beat,
                    cited_facts=cited_facts,
                    sport=effective_sport,
                    timing=timing,
                    output_path=asset_file,
                )
            else:
                # Search and retrieve photo with bounded per-beat timeout so stalled hosts fail fast
                try:
                    asset = await asyncio.wait_for(
                        self._fetch_or_fallback_photo(
                            job_id=job_id,
                            beat=beat,
                            cited_facts=cited_facts,
                            sport=effective_sport,
                            timing=timing,
                            output_path=asset_file,
                            exclude_attributions=used_attributions,
                            deadline=stage_start + network_budget,
                        ),
                        timeout=beat_timeout,
                    )
                except asyncio.TimeoutError:
                    logger.warning("Media search timed out for beat %d; generating PIL fallback card", beat.beat_id)
                    asset = self._create_stat_card_asset(
                        job_id=job_id,
                        beat=beat,
                        cited_facts=cited_facts,
                        sport=effective_sport,
                        timing=timing,
                        output_path=asset_file,
                    )
                if asset.media_type == MediaType.PHOTO and asset.attribution:
                    used_attributions.add(asset.attribution)

            fetched_rights = self.fetcher.last_asset_rights or {}
            rights_items.append(
                {
                    "asset_id": asset.asset_id,
                    "provider": asset.source_provider,
                    "raw_license": fetched_rights.get("raw_license"),
                    "source_url": fetched_rights.get("source_url") or "local://generated",
                    "attribution": asset.attribution,
                }
            )
            assets.append(asset)
            providers_used.add(asset.source_provider)

        # 3. Save media assets + normalized Rights Ledger to database
        self.db.save_media_assets(assets, replace_all_for_job=True)
        self.rights_manager.record_job_rights(job_id, rights_items)

        total_duration = assets[-1].end_sec if assets else 0.0
        result = MediaStageResult(
            job_id=job_id,
            assets=assets,
            total_assets=len(assets),
            total_duration_seconds=round(total_duration, 2),
            providers_used=sorted(list(providers_used)),
        )

        # 4. Advance pipeline state to MEDIA_READY
        self.state_machine.record_stage_execution(
            job_id=job_id,
            stage_name=StageName.MEDIA,
            input_data={
                "beats_count": len(script.beats),
                "sport": effective_sport.value,
            },
            output_data=result.model_dump(mode="json"),
            success=True,
            allow_rerun=True,
        )

        logger.info(
            "Completed media grounding stage for job %s: %d assets generated (providers: %s)",
            job_id,
            len(assets),
            ", ".join(providers_used),
        )

        return result

    def _get_effective_sport(
        self,
        job_id: str,
        fallback_sport,
        script: GeneratedScript,
        facts: List[ExtractedFact],
    ):
        """Infer true sport from stored source URLs, script text, and fact claims."""
        try:
            sources = self.db.get_sources_for_job(job_id) or []
        except Exception:
            sources = []

        urls = [s.url for s in sources if getattr(s, "url", None)]
        texts = [script.headline] + [b.spoken_text for b in script.beats] + [f.claim for f in facts]
        effective = resolve_effective_sport(fallback_sport=fallback_sport, urls=urls, texts=texts)
        if effective != fallback_sport:
            logger.warning(
                "Job %s stored as %s, but content indicates %s; using %s for media grounding",
                job_id,
                fallback_sport.value,
                effective.value,
                effective.value,
            )
        return effective

    def _get_beat_timings(self, job_id: str, script: GeneratedScript) -> Dict[int, Dict[str, float]]:
        """Extract contiguous visual timing bounds per beat covering inter-beat pauses."""
        timings: Dict[int, Dict[str, float]] = {}
        latest_run = self.db.get_latest_stage_run(job_id=job_id, stage_name=StageName.VOICE)

        if latest_run and latest_run.status == "COMPLETED":
            try:
                data = json.loads(latest_run.output_json)
                voice_res = VoiceStageResult(**data)
                ordered = list(voice_res.beat_timings)
                if ordered:
                    total_audio_ms = int(round((voice_res.total_duration_seconds or 0.0) * 1000))
                    for idx, bt in enumerate(ordered):
                        start_ms = 0 if idx == 0 else bt.start_ms
                        if idx + 1 < len(ordered):
                            end_ms = max(bt.end_ms, ordered[idx + 1].start_ms)
                        else:
                            end_ms = max(bt.end_ms, total_audio_ms)
                        dur_ms = max(0, end_ms - start_ms)
                        timings[bt.beat_id] = {
                            "start_ms": start_ms,
                            "end_ms": end_ms,
                            "duration_seconds": dur_ms / 1000.0,
                        }
            except Exception as e:
                logger.debug("Could not parse beat timings from voice stage: %s", str(e))

        # Fallback estimation if voice stage hasn't run yet
        if not timings:
            accum_ms = 0
            for b in script.beats:
                dur_ms = int((b.estimated_duration_seconds or 6.0) * 1000)
                timings[b.beat_id] = {
                    "start_ms": accum_ms,
                    "end_ms": accum_ms + dur_ms,
                    "duration_seconds": dur_ms / 1000.0,
                }
                accum_ms += dur_ms

        return timings

    def _clean_entity(self, text: str) -> Optional[str]:
        """Strip possessives and boundary stop words from an entity name."""
        t = re.sub(r"['’]s\b", "", text).strip()
        tokens = t.split()
        while tokens and tokens[0].lower() in STOP_WORDS:
            tokens.pop(0)
        while tokens and tokens[-1].lower() in STOP_WORDS:
            tokens.pop()
        cleaned = " ".join(tokens).strip()
        if len(cleaned) >= 3 and cleaned.lower() not in STOP_WORDS and not cleaned.isdigit():
            return cleaned
        return None

    def _is_person_name(self, name: str) -> bool:
        """Heuristic to determine if a multi-word entity is likely a person."""
        words = name.split()
        if len(words) < 2 or len(words) > 3:
            return False
        lower = name.lower()
        if lower in NON_PERSON_PHRASES or any(ex in lower for ex in NON_PERSON_PHRASES):
            return False
        last_word = words[-1].lower()
        if last_word in VENUE_SUFFIXES or last_word in NON_PERSON_LAST_WORDS:
            return False
        return True

    def _extract_people(self, beat: ScriptBeat, cited_facts: List[ExtractedFact]) -> List[str]:
        """Extract athlete and manager names from cited facts and spoken text."""
        found: List[str] = []
        for f in cited_facts:
            for ent in f.normalized_entities:
                cleaned = self._clean_entity(ent)
                if cleaned and self._is_person_name(cleaned):
                    if cleaned not in found:
                        found.append(cleaned)

        # Match standard "First Last" names as well as initialled names like "KL Rahul" or "MS Dhoni"
        candidates = re.findall(r"\b(?:[A-Z]{2,3}|[A-Z][a-z]+)(?:\s+[A-Z][a-z]+){1,2}\b", beat.spoken_text)
        for c in candidates:
            cleaned = self._clean_entity(c)
            if cleaned and self._is_person_name(cleaned):
                if cleaned not in found:
                    found.append(cleaned)
        return found

    def _has_named_person(self, beat: ScriptBeat, cited_facts: List[ExtractedFact]) -> bool:
        """Check if the beat explicitly features a named athlete or coach."""
        return len(self._extract_people(beat, cited_facts)) > 0

    def _extract_venues(self, beat: ScriptBeat, cited_facts: List[ExtractedFact]) -> List[str]:
        """Extract stadium, ground, or circuit names from spoken text and cited facts."""
        venues: List[str] = []
        texts = [beat.spoken_text] + [ent for f in cited_facts for ent in f.normalized_entities]
        for txt in texts:
            for m in VENUE_PATTERN.findall(txt):
                cleaned = self._clean_entity(m)
                if cleaned and cleaned not in venues:
                    venues.append(cleaned)
        return venues

    def _extract_teams_and_places(
        self,
        beat: ScriptBeat,
        cited_facts: List[ExtractedFact],
        excluded_names: List[str],
    ) -> List[str]:
        """Extract verified team, nation, or host-city entities without splitting names or grabbing fillers."""
        entities: List[str] = []
        excluded_tokens = {tok.lower() for name in excluded_names for tok in name.split()}

        # 1. Grounded multi-word or single-word non-person entities from cited facts
        for f in cited_facts:
            for ent in f.normalized_entities:
                cleaned = self._clean_entity(ent)
                if cleaned and not self._is_person_name(cleaned) and cleaned not in excluded_names:
                    if cleaned not in entities:
                        entities.append(cleaned)

        # 2. Match known countries/nations/clubs present in spoken text (even for hooks with no citations)
        spoken_lower = beat.spoken_text.lower()
        for known in sorted(COUNTRIES_AND_NATIONS | KNOWN_CLUBS_AND_TEAMS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(known)}\b", spoken_lower):
                pretty = known.title()
                if (
                    pretty.lower() not in {e.lower() for e in entities}
                    and known not in excluded_tokens
                    and pretty not in excluded_names
                ):
                    entities.append(pretty)

        return entities

    def _build_queries_for_beat(
        self, beat: ScriptBeat, cited_facts: List[ExtractedFact], sport
    ) -> List[str]:
        """Construct targeted, sports-grounded search queries in strict priority order."""
        queries: List[str] = []

        # 1. Athlete or manager names (highest visual relevance for sports fans)
        people = self._extract_people(beat, cited_facts)
        for p in people:
            q_sport = f"{p} {sport.value}"
            if q_sport not in queries:
                queries.append(q_sport)
            if p not in queries:
                queries.append(p)

        # 2. Venues / Stadiums / Grounds / Circuits
        venues = self._extract_venues(beat, cited_facts)
        for venue in venues:
            q_venue = f"{venue} {sport.value}" if sport.value not in venue.lower() else venue
            if q_venue not in queries:
                queries.append(q_venue)
            if venue not in queries:
                queries.append(venue)

        # 3. Teams / Nations / Host Locations with sports context
        teams = self._extract_teams_and_places(beat, cited_facts, people + venues)
        is_celebration = (
            beat.beat_type.value == "hook"
            or (
                bool(re.search(r"\b(?:win|won|stun|stunned|victory|champion)\b", beat.spoken_text, re.IGNORECASE))
                and "without a winner" not in beat.spoken_text.lower()
            )
        )
        for t in teams:
            is_nation = t.lower() in COUNTRIES_AND_NATIONS
            if is_nation:
                if is_celebration:
                    queries.append(f"{t} national {sport.value} team celebration")
                    queries.append(f"{t} {sport.value} celebration")
                queries.append(f"{t} national {sport.value} team")
                queries.append(f"{t} {sport.value} team")
            else:
                if is_celebration:
                    queries.append(f"{t} {sport.value} celebration")
                queries.append(f"{t} {sport.value}")

        # 4. Contextual action fallbacks
        if beat.beat_type.value == "hook" or any(k in beat.spoken_text.lower() for k in ("goal", "stun", "century", "wickets", "pole")):
            queries.append(f"{sport.value} match celebration")
            queries.append(f"{sport.value} match action")
        elif "crowd" in beat.spoken_text.lower() or "stadium" in beat.spoken_text.lower() or beat.beat_type.value == "closing":
            queries.append(f"{sport.value} stadium atmosphere")
            queries.append(f"stadium {sport.value} crowd")
        else:
            queries.append(f"{sport.value} match action")
            queries.append(f"{sport.value} action celebration")

        # Preserve order while deduplicating exact query strings
        deduped: List[str] = []
        for q in queries:
            if q not in deduped:
                deduped.append(q)
        return deduped

    def _is_stat_beat(self, beat: ScriptBeat, cited_facts: List[ExtractedFact]) -> bool:
        """Determine if a beat is best depicted as a dedicated numerical stat card.
        
        Rules:
        - If the beat names an athlete or manager, always prefer their photo.
        - Never generate stat cards for match minutes (e.g. 65 minutes).
        - Only generate for genuine milestones / records (e.g. 43-game unbeaten run).
        """
        if self._has_named_person(beat, cited_facts):
            return False

        has_record_fact = any(
            f.fact_type == FactType.RECORD
            and f.normalized_value
            and any(c.isdigit() for c in f.normalized_value)
            for f in cited_facts
        )
        if has_record_fact:
            return True

        has_streak_pattern = bool(
            re.search(r"\b(\d+)\s*-(?:game|match|race|run|win|goal)\b", beat.spoken_text, re.IGNORECASE)
            or re.search(r"\b(\d+)\s+(?:games|matches|races|runs|wins)\s+unbeaten\b", beat.spoken_text, re.IGNORECASE)
            or re.search(r"\b\d+(?:st|nd|rd|th)\s+(?:win|title|pole|goal|century)\b", beat.spoken_text, re.IGNORECASE)
        )
        return has_streak_pattern

    def _create_cta_card_asset(
        self,
        job_id: str,
        beat: ScriptBeat,
        headline: str,
        sport,
        timing: Dict[str, float],
        output_path: Path,
    ) -> MediaAsset:
        """Generate a PIL Like & Subscribe CTA still card asset for a CTA beat."""
        self.card_generator.generate_cta_card(
            headline=headline,
            spoken_text=beat.spoken_text,
            sport=sport,
            output_path=output_path,
        )
        return MediaAsset(
            asset_id=f"media_{job_id}_beat_{beat.beat_id}",
            job_id=job_id,
            beat_id=beat.beat_id,
            media_type=MediaType.GRAPHIC,
            file_path=str(output_path),
            source_provider="pil_cta_card",
            attribution="Generated Like & Subscribe CTA",
            headline="Like & Subscribe CTA",
            caption_text=beat.spoken_text,
            start_ms=int(timing["start_ms"]),
            end_ms=int(timing["end_ms"]),
            duration_seconds=round(timing["duration_seconds"], 2),
            query_used="like_subscribe_cta",
        )

    def _create_stat_card_asset(
        self,
        job_id: str,
        beat: ScriptBeat,
        cited_facts: List[ExtractedFact],
        sport,
        timing: Dict[str, float],
        output_path: Path,
    ) -> MediaAsset:
        """Generate a PIL stat card for an official milestone or numerical streak."""
        stat_val = None
        stat_lbl = "OFFICIAL RECORD"
        evidence_source = "VERIFIED GROUNDING"

        # 1. Search for RECORD facts with digits (skip quotes and sentiment words)
        for f in cited_facts:
            if f.fact_type == FactType.RECORD and f.normalized_value and any(c.isdigit() for c in f.normalized_value):
                stat_val = f"{f.normalized_value} GAMES" if "game" in f.claim.lower() or "unbeaten" in f.claim.lower() else f.normalized_value
                stat_lbl = "UNBEATEN STREAK" if "unbeaten" in f.claim.lower() else (f.claim[:36].upper() if f.claim else "OFFICIAL RECORD")
                if f.attribution_outlet:
                    evidence_source = f"{f.attribution_outlet} // {f.source_tier.value.upper()}"
                break

        # 2. Search for explicit streak pattern in spoken text
        if not stat_val:
            m = re.search(r"\b(\d+)\s*-(?:game|match|race|run|win|goal)s?\b", beat.spoken_text, re.IGNORECASE)
            if m:
                stat_val = f"{m.group(1)} GAMES"
                stat_lbl = "UNBEATEN STREAK"
            else:
                m2 = re.search(r"\b(\d+(?:st|nd|rd|th))\b", beat.spoken_text, re.IGNORECASE)
                if m2:
                    stat_val = m2.group(1).upper()
                    stat_lbl = "CAREER MILESTONE"

        if not stat_val:
            stat_val = "UNBEATEN"
            stat_lbl = "HISTORIC STREAK"

        self.card_generator.generate_stat_card(
            headline=beat.spoken_text,
            stat_value=stat_val,
            stat_label=stat_lbl,
            detail_text=beat.spoken_text,
            sport=sport,
            output_path=output_path,
            evidence_source=evidence_source,
        )

        return MediaAsset(
            asset_id=f"media_{job_id}_beat_{beat.beat_id}",
            job_id=job_id,
            beat_id=beat.beat_id,
            media_type=MediaType.STAT_CARD,
            file_path=str(output_path),
            source_provider="pil_stat_card",
            attribution=evidence_source,
            headline=stat_val,
            caption_text=beat.spoken_text,
            start_ms=int(timing["start_ms"]),
            end_ms=int(timing["end_ms"]),
            duration_seconds=round(timing["duration_seconds"], 2),
            query_used=stat_val,
        )

    async def _fetch_or_fallback_photo(
        self,
        job_id: str,
        beat: ScriptBeat,
        cited_facts: List[ExtractedFact],
        sport,
        timing: Dict[str, float],
        output_path: Path,
        exclude_attributions: Optional[Set[str]] = None,
        deadline: Optional[float] = None,
    ) -> MediaAsset:
        """Fetch high-quality photo prioritizing Wikimedia across entity queries before stock fallback."""
        queries = self._build_queries_for_beat(beat, cited_facts, sport)
        people = self._extract_people(beat, cited_facts)
        person_queries = {f"{p} {sport.value}" for p in people} | set(people)

        fetch_result = None
        used_query = None

        # Pass 1: Search Wikimedia Commons across top candidate queries first so specific
        # athletes, venues, and teams are never shadowed by generic Pexels/Pixabay stock.
        for q in queries[:3]:
            if deadline is not None and time.monotonic() > deadline:
                break
            fetch_result = await self.fetcher.search_and_download(
                query=q,
                output_path=output_path,
                sport=sport,
                prefer_provider="wikimedia",
                exclude_attributions=exclude_attributions,
            )
            if fetch_result:
                used_query = q
                break

        # Pass 2: Fall back to Pexels & Pixabay using top non-person team/venue/action queries.
        if not fetch_result:
            stock_queries = ([q for q in queries if q not in person_queries] or queries)[:2]
            for q in stock_queries:
                if deadline is not None and time.monotonic() > deadline:
                    break
                for stock_prov in ("pexels", "pixabay"):
                    if deadline is not None and time.monotonic() > deadline:
                        break
                    fetch_result = await self.fetcher.search_and_download(
                        query=q,
                        output_path=output_path,
                        sport=sport,
                        prefer_provider=stock_prov,
                        exclude_attributions=exclude_attributions,
                    )
                    if fetch_result:
                        used_query = q
                        break
                if fetch_result:
                    break

        if fetch_result:
            provider, attribution = fetch_result
            return MediaAsset(
                asset_id=f"media_{job_id}_beat_{beat.beat_id}",
                job_id=job_id,
                beat_id=beat.beat_id,
                media_type=MediaType.PHOTO,
                file_path=str(output_path),
                source_provider=provider,
                attribution=attribution,
                headline=used_query.title() if used_query else beat.spoken_text[:30],
                caption_text=beat.spoken_text,
                start_ms=int(timing["start_ms"]),
                end_ms=int(timing["end_ms"]),
                duration_seconds=round(timing["duration_seconds"], 2),
                query_used=used_query,
            )

        # Graceful fallback: generate a styled PIL graphic card if network providers yield no image
        logger.info("No network image found for beat %d; falling back to PIL card", beat.beat_id)
        return self._create_stat_card_asset(
            job_id=job_id,
            beat=beat,
            cited_facts=cited_facts,
            sport=sport,
            timing=timing,
            output_path=output_path,
        )

    async def replace_beat_visual(
        self,
        job_id: str,
        beat_id: int,
        query: Optional[str] = None,
        provider: Optional[str] = "all",
        media_type: Optional[str] = "photo",
        stat_value: Optional[str] = None,
        stat_label: Optional[str] = None,
        detail_text: Optional[str] = None,
    ) -> MediaAsset:
        """Manually replace or regenerate the visual asset for a single beat."""
        job = self.db.get_job(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")

        script = self.db.get_script_for_job(job_id)
        if not script or not script.beats:
            raise ValueError(f"No script beats found for job {job_id}")

        target_beat = next((b for b in script.beats if b.beat_id == beat_id), None)
        if not target_beat:
            raise ValueError(f"Beat {beat_id} not found in script for job {job_id}")

        existing_asset = self.db.get_media_asset_for_beat(job_id, beat_id)
        beat_timings = self._get_beat_timings(job_id, script)
        timing = beat_timings.get(
            beat_id,
            {
                "start_ms": existing_asset.start_ms if existing_asset else 0,
                "end_ms": existing_asset.end_ms if existing_asset else 5000,
                "duration_seconds": existing_asset.duration_seconds if existing_asset else 5.0,
            },
        )

        job_assets_dir = self.assets_dir / job_id
        job_assets_dir.mkdir(parents=True, exist_ok=True)
        output_path = job_assets_dir / f"beat_{beat_id}.jpg"

        facts = self.db.get_facts_for_job(job_id)
        facts_by_id = {f.fact_id: f for f in facts}
        cited_facts = [facts_by_id[fid] for fid in target_beat.cited_fact_ids if fid in facts_by_id]
        effective_sport = self._get_effective_sport(job_id, job.sport, script, facts)

        if media_type in ("graphic", "cta_card"):
            updated_asset = self._create_cta_card_asset(
                job_id=job_id,
                beat=target_beat,
                headline=script.headline,
                sport=effective_sport,
                timing=timing,
                output_path=output_path,
            )
        elif media_type == "stat_card":
            val = stat_value.strip() if stat_value and stat_value.strip() else "KEY STAT"
            lbl = stat_label.strip() if stat_label and stat_label.strip() else "OFFICIAL RECORD"
            dtl = detail_text.strip() if detail_text and detail_text.strip() else target_beat.spoken_text
            self.card_generator.generate_stat_card(
                headline=target_beat.spoken_text,
                stat_value=val,
                stat_label=lbl,
                detail_text=dtl,
                sport=effective_sport,
                output_path=output_path,
                evidence_source="USER CUSTOMIZED",
            )
            updated_asset = MediaAsset(
                asset_id=f"media_{job_id}_beat_{beat_id}",
                job_id=job_id,
                beat_id=beat_id,
                media_type=MediaType.STAT_CARD,
                file_path=str(output_path),
                source_provider="pil_stat_card",
                attribution="User Custom Stat Card",
                headline=val,
                caption_text=target_beat.spoken_text,
                start_ms=int(timing["start_ms"]),
                end_ms=int(timing["end_ms"]),
                duration_seconds=round(timing["duration_seconds"], 2),
                query_used=val,
            )
        else:
            q = query.strip() if query and query.strip() else self._build_queries_for_beat(target_beat, cited_facts, effective_sport)[0]
            pref = None if provider == "all" else provider
            fetch_res = await self.fetcher.search_and_download(
                query=q,
                output_path=output_path,
                sport=effective_sport,
                prefer_provider=pref,
            )
            if not fetch_res:
                raise ValueError(f"Could not find any suitable images for query '{q}' (provider: {provider})")

            prov, attr = fetch_res
            updated_asset = MediaAsset(
                asset_id=f"media_{job_id}_beat_{beat_id}",
                job_id=job_id,
                beat_id=beat_id,
                media_type=MediaType.PHOTO,
                file_path=str(output_path),
                source_provider=prov,
                attribution=attr,
                headline=q.title(),
                caption_text=target_beat.spoken_text,
                start_ms=int(timing["start_ms"]),
                end_ms=int(timing["end_ms"]),
                duration_seconds=round(timing["duration_seconds"], 2),
                query_used=q,
            )

        self.db.save_media_assets([updated_asset])
        return updated_asset

    @staticmethod
    def build_thumbnail_data_url(image_path: Path, max_size: tuple[int, int] = (360, 640), quality: int = 72) -> Optional[str]:
        """Encode a compact JPEG preview data URL so UI previews survive serverless container hops."""
        if not image_path.exists():
            return None
        try:
            with Image.open(image_path) as img:
                preview = img.convert("RGB")
                preview.thumbnail(max_size, Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                preview.save(buf, format="JPEG", quality=quality)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                return f"data:image/jpeg;base64,{b64}"
        except Exception as e:
            logger.debug("Failed to encode thumbnail for %s: %s", image_path, str(e))
            return None

    async def ensure_beat_image_on_disk(self, job_id: str, asset: MediaAsset) -> Optional[Path]:
        """Recover a missing beat visual on disk (e.g., after a serverless /tmp container hop)."""
        image_path = Path(asset.file_path)
        if image_path.exists() and image_path.stat().st_size > 0:
            return image_path

        # Normalize into this container's configured assets_dir
        target_path = self.assets_dir / job_id / f"beat_{asset.beat_id}.jpg"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists() and target_path.stat().st_size > 0:
            return target_path

        job = self.db.get_job(job_id)
        script = self.db.get_script_for_job(job_id)
        facts = self.db.get_facts_for_job(job_id)
        if not job or not script:
            return None

        effective_sport = self._get_effective_sport(job_id, job.sport, script, facts)
        target_beat = next((b for b in script.beats if b.beat_id == asset.beat_id), None)
        timing = {
            "start_ms": asset.start_ms,
            "end_ms": asset.end_ms,
            "duration_seconds": asset.duration_seconds,
        }

        if asset.media_type == MediaType.GRAPHIC or asset.source_provider == "pil_cta_card":
            self.card_generator.generate_cta_card(
                headline=script.headline,
                spoken_text=asset.caption_text or (target_beat.spoken_text if target_beat else ""),
                sport=effective_sport,
                output_path=target_path,
            )
            return target_path if target_path.exists() else None

        if asset.media_type == MediaType.PHOTO and asset.query_used:
            pref = asset.source_provider if asset.source_provider in ("wikimedia", "pexels", "pixabay") else None
            try:
                res = await asyncio.wait_for(
                    self.fetcher.search_and_download(
                        query=asset.query_used,
                        output_path=target_path,
                        sport=effective_sport,
                        prefer_provider=pref,
                    ),
                    timeout=6.0,
                )
                if res and target_path.exists():
                    return target_path
            except Exception as e:
                logger.debug("On-demand photo recovery failed for beat %d: %s", asset.beat_id, str(e))

        facts_by_id = {f.fact_id: f for f in facts}
        cited_facts = [facts_by_id[fid] for fid in (target_beat.cited_fact_ids if target_beat else []) if fid in facts_by_id]
        self.card_generator.generate_stat_card(
            headline=asset.caption_text or asset.headline,
            stat_value=asset.headline[:24] if asset.media_type == MediaType.STAT_CARD else "STORY BEAT",
            stat_label="VERIFIED SPOTLIGHT" if asset.media_type == MediaType.PHOTO else "OFFICIAL RECORD",
            detail_text=asset.caption_text or (target_beat.spoken_text if target_beat else asset.headline),
            sport=effective_sport,
            output_path=target_path,
            evidence_source=asset.attribution or "VERIFIED GROUNDING",
        )
        return target_path if target_path.exists() else None

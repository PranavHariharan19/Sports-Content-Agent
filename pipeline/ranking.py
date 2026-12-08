import asyncio
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Optional

from app.logging_config import get_logger
from llm.router import LLMRouter
from pipeline.pageviews import GoogleTrendsClient, WikipediaPageviewsClient
from pipeline.sources_trust import SourceTrustManager
from schemas.common import SourceTier, SportType
from schemas.config import PipelineConfig
from schemas.discovery import StoryCluster, ViralityBreakdown
from schemas.llm import LLMRequest

logger = get_logger(__name__)


class ViralityRankingEngine:
    """Computes deterministic virality scores and ranks story candidates."""

    def __init__(
        self,
        trust_manager: SourceTrustManager,
        pipeline_config: Optional[PipelineConfig] = None,
        llm_router: Optional[LLMRouter] = None,
        pageviews_client: Optional[WikipediaPageviewsClient] = None,
        trends_client: Optional[GoogleTrendsClient] = None,
        db: Optional[Any] = None,
    ):
        self.trust_manager = trust_manager
        self.config = pipeline_config or PipelineConfig()
        self.llm_router = llm_router
        self.pageviews_client = pageviews_client or WikipediaPageviewsClient()
        self.trends_client = trends_client or GoogleTrendsClient()
        self.db = db

    def compute_novelty_and_analytics_adjustments(
        self,
        cluster: StoryCluster,
        sport: SportType,
    ) -> tuple[float, float]:
        """Balance crowded stories with novelty boost & recent channel/analytics feedback."""
        novelty_adj = 0.0
        analytics_adj = 0.0

        # Slightly penalize overcrowded mega-wire topics covered by >6 outlets; boost distinct mid-size analytical scoops
        domain_cnt = len(cluster.independent_domains)
        if 2 <= domain_cnt <= 4:
            novelty_adj += 4.0
        elif domain_cnt >= 7:
            novelty_adj -= 5.0

        if self.db is not None:
            try:
                recent_publishes = self.db.list_recent_publishes(days=14, decisions=["publish", "drop"])
                cur_ents = {e.lower() for e in cluster.entities if e}
                repeats = sum(
                    1
                    for r in recent_publishes
                    if cur_ents & {str(pe).lower() for pe in (r.get("entities") or [])}
                )
                if repeats:
                    novelty_adj -= min(20.0, repeats * 8.0)

                perf = self.db.get_format_performance(sport=sport.value)
                if perf:
                    avg_ret = sum(v["avg_view_percentage"] for v in perf.values()) / len(perf)
                    analytics_adj = round(max(-4.0, min(6.0, (avg_ret - 55.0) * 0.15)), 2)
            except Exception:
                pass

        return round(novelty_adj, 2), round(analytics_adj, 2)

    def compute_recency_score(self, age_hours: float) -> float:
        """Calculate recency score (0-25) using linear decay over max_story_age_hours."""
        max_age = float(self.config.max_story_age_hours)
        if age_hours >= max_age:
            return 0.0
        ratio = max(0.0, 1.0 - (age_hours / max_age))
        return round(25.0 * ratio, 2)

    def compute_sources_score(self, cluster: StoryCluster) -> float:
        """Calculate score (0-25) based on independent domains and trust tiers."""
        domain_count = len(cluster.independent_domains)
        if domain_count == 0:
            return 0.0

        # Base score from number of distinct domains: 1 -> 8, 2 -> 15, 3 -> 20, 4+ -> 24
        base = min(24.0, domain_count * 6.0)

        # Bonus for presence of Tier 1 official body
        has_tier_1 = any(a.source_tier == SourceTier.TIER_1 for a in cluster.articles)
        tier_1_bonus = 2.0 if has_tier_1 else 0.0

        return round(min(25.0, base + tier_1_bonus), 2)

    def compute_reddit_velocity_score(self, cluster: StoryCluster) -> float:
        """Calculate social discussion velocity (0-25) from Reddit upvotes/comments."""
        total_activity = sum(
            a.reddit_score + (a.reddit_comments * 2.0)
            for a in cluster.articles
        )
        if total_activity <= 0:
            return 0.0

        # Activity per hour
        safe_age = max(0.5, cluster.age_hours)
        velocity = total_activity / safe_age

        # Scale velocity to 0-25 (velocity of 50+/hr reaches max)
        score = min(25.0, (velocity / 50.0) * 25.0)
        return round(score, 2)

    def compute_star_weight_score(self, cluster: StoryCluster, sport: SportType) -> float:
        """Calculate star entity relevance weight (0-15)."""
        star_entities = {e.lower() for e in self.trust_manager.get_star_entities(sport)}
        matched = [e for e in cluster.entities if e.lower() in star_entities]

        if not matched:
            return 0.0
        elif len(matched) == 1:
            return 8.0
        else:
            return 15.0

    async def compute_pageview_score(
        self,
        cluster: StoryCluster,
        client: Optional[Any] = None,
        entity_cache: Optional[Dict[str, int]] = None,
    ) -> float:
        """Query Wikipedia pageviews for cluster entities (0-10)."""
        if not cluster.entities:
            return 0.0

        # Check the primary entity
        primary_entity = cluster.entities[0]
        cache_key = primary_entity.strip().lower()
        if entity_cache is not None and cache_key in entity_cache:
            views = entity_cache[cache_key]
        else:
            if client is not None:
                views = await self.pageviews_client.get_pageviews(primary_entity, days=7, client=client)
            else:
                views = await self.pageviews_client.get_pageviews(primary_entity, days=7)
            if entity_cache is not None:
                entity_cache[cache_key] = views
        return self.pageviews_client.compute_pageview_score(views)

    async def compute_llm_emotion_subscore(self, cluster: StoryCluster) -> Optional[float]:
        """Optional LLM sub-score (0-10) for emotional impact or controversy."""
        if not self.llm_router:
            return None

        prompt = (
            f"Headline: {cluster.primary_headline}\n"
            f"Entities: {', '.join(cluster.entities)}\n"
            "Score this sports story on a scale of 0.0 to 10.0 for controversy, fan emotional reaction, "
            "and debate potential. Return JSON: {\"emotion_score\": <number between 0.0 and 10.0>}."
        )

        req = LLMRequest(
            prompt=prompt,
            system_prompt="You are a sports engagement analyst. Output valid JSON only.",
            temperature=0.0,
            response_schema={"type": "object", "properties": {"emotion_score": {"type": "number"}}},
        )

        try:
            resp = await self.llm_router.generate(req)
            data = json.loads(resp.text)
            score = float(data.get("emotion_score", 5.0))
            return round(min(10.0, max(0.0, score)), 2)
        except Exception as e:
            logger.debug("LLM emotion subscore failed for '%s': %s", cluster.primary_headline, str(e))
            return None

    async def score_and_rank_clusters(
        self,
        clusters: List[StoryCluster],
        sport: SportType,
        include_llm_emotion: bool = False,
    ) -> List[StoryCluster]:
        """Score each cluster deterministically, filter expired stories, and return top candidates."""
        max_age = float(self.config.max_story_age_hours)
        candidate_count = self.config.candidate_stories_count

        eligible_clusters = [c for c in clusters if c.age_hours <= max_age]
        if not eligible_clusters:
            return []

        # Query Wikipedia pageviews concurrently sharing one HTTP client & per-batch entity cache
        import httpx
        pv_semaphore = asyncio.Semaphore(8)
        entity_cache: Dict[str, int] = {}

        async with httpx.AsyncClient(timeout=self.pageviews_client.timeout_seconds) as pv_client:
            async def _safe_pageview(cluster: StoryCluster) -> float:
                async with pv_semaphore:
                    try:
                        return await self.compute_pageview_score(cluster, client=pv_client, entity_cache=entity_cache)
                    except TypeError:
                        return await self.compute_pageview_score(cluster)
                    except Exception as e:
                        logger.debug("Pageview scoring error for '%s': %s", cluster.primary_headline, str(e))
                        return 0.0

            pageview_scores = await asyncio.gather(*(_safe_pageview(c) for c in eligible_clusters))

        scored_clusters: List[StoryCluster] = []
        for cluster, pageviews in zip(eligible_clusters, pageview_scores):
            recency = self.compute_recency_score(cluster.age_hours)
            sources = self.compute_sources_score(cluster)
            reddit = self.compute_reddit_velocity_score(cluster)
            star = self.compute_star_weight_score(cluster, sport)

            deterministic_total = round(recency + sources + reddit + star + pageviews, 2)
            deterministic_total = min(100.0, max(0.0, deterministic_total))
            novelty_adj, analytics_adj = (0.0, 0.0)
            if self.db is not None:
                novelty_adj, analytics_adj = self.compute_novelty_and_analytics_adjustments(cluster, sport)
            final = round(min(100.0, max(0.0, deterministic_total + novelty_adj + analytics_adj)), 1)

            cluster.virality = ViralityBreakdown(
                recency_score=recency,
                sources_score=sources,
                reddit_velocity_score=reddit,
                star_weight_score=star,
                pageview_interest_score=pageviews,
                deterministic_score=deterministic_total,
                novelty_adjustment=novelty_adj,
                analytics_boost=analytics_adj,
                llm_emotion_score=None,
                final_score=final,
            )
            scored_clusters.append(cluster)

        # Sort descending deterministically first
        scored_clusters.sort(key=lambda c: c.virality.final_score, reverse=True)

        # Evaluate optional LLM emotion score concurrently on top shortlist only
        if include_llm_emotion and scored_clusters:
            shortlist = scored_clusters[: max(candidate_count, min(len(scored_clusters), candidate_count + 4))]
            emotion_sem = asyncio.Semaphore(4)

            async def _safe_emotion(c: StoryCluster) -> Optional[float]:
                async with emotion_sem:
                    return await self.compute_llm_emotion_subscore(c)

            emotion_scores = await asyncio.gather(*(_safe_emotion(c) for c in shortlist))
            for cluster, emotion_score in zip(shortlist, emotion_scores):
                if emotion_score is not None:
                    det_total = cluster.virality.deterministic_score
                    cluster.virality.llm_emotion_score = emotion_score
                    cluster.virality.final_score = round(min(100.0, (0.90 * det_total) + (1.0 * emotion_score)), 1)

            scored_clusters.sort(key=lambda c: c.virality.final_score, reverse=True)

        top_candidates = scored_clusters[:candidate_count]
        logger.info(
            "Ranked %d clusters for %s, selected top %d candidates (highest score: %.1f)",
            len(scored_clusters),
            sport.value,
            len(top_candidates),
            top_candidates[0].virality.final_score if top_candidates else 0.0,
        )
        return top_candidates

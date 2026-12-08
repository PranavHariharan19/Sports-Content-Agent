"""Originality Gate checking anti-paraphrase overlap and channel repetition."""
from datetime import datetime, timedelta, timezone
import math
import re
from typing import Any, Counter, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from schemas.config import OriginalityConfig
from schemas.insights import InsightBundle
from schemas.script import BeatType, GeneratedScript
from schemas.sources import StoredSource

logger = get_logger(__name__)


class OriginalityVerdict(BaseModel):
    job_id: str
    passed: bool
    source_ngram_overlap: float = 0.0
    source_semantic_sim: float = 0.0
    max_channel_similarity: float = 0.0
    similar_past_job_id: Optional[str] = None
    cooldown_violation: bool = False
    reasons: List[str] = Field(default_factory=list)


class OriginalityGate:
    """Rejects scripts that paraphrase single articles too closely or repeat recent uploads."""

    def __init__(self, db: DatabaseManager, config: Optional[OriginalityConfig] = None):
        self.db = db
        self.config = config or OriginalityConfig()

    @staticmethod
    def _ngrams(text: str, n: int = 4) -> Set[str]:
        words = re.findall(r"\b[a-z0-9]+\b", (text or "").lower())
        if len(words) < n:
            return {" ".join(words)} if words else set()
        return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}

    @staticmethod
    def _cosine_similarity(text1: str, text2: str) -> float:
        stop = {
            "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
            "is", "are", "was", "were", "with", "that", "this", "from", "by", "as",
        }
        w1 = [w for w in re.findall(r"\b[a-z0-9]{2,}\b", (text1 or "").lower()) if w not in stop]
        w2 = [w for w in re.findall(r"\b[a-z0-9]{2,}\b", (text2 or "").lower()) if w not in stop]
        if not w1 or not w2:
            return 0.0
        c1, c2 = Counter(w1), Counter(w2)
        dot = sum(c1[k] * c2[k] for k in c1.keys() & c2.keys())
        n1 = math.sqrt(sum(v * v for v in c1.values()))
        n2 = math.sqrt(sum(v * v for v in c2.values()))
        return (dot / (n1 * n2)) if (n1 > 0 and n2 > 0) else 0.0

    def evaluate(
        self,
        job_id: str,
        script: GeneratedScript,
        sources: List[StoredSource],
        insight_bundle: Optional[InsightBundle] = None,
    ) -> OriginalityVerdict:
        """Evaluate editorial script against source articles and recent channel history."""
        editorial_text = " ".join(
            b.spoken_text for b in script.beats if b.beat_type != BeatType.CTA
        ).strip()
        script_ngrams = self._ngrams(editorial_text, n=4)

        max_src_overlap = 0.0
        max_src_sem = 0.0
        for src in sources:
            if not src.cleaned_text:
                continue
            src_ngrams = self._ngrams(src.cleaned_text, n=4)
            if script_ngrams and src_ngrams:
                containment = len(script_ngrams & src_ngrams) / max(1, len(script_ngrams))
                max_src_overlap = max(max_src_overlap, containment)
            sem = self._cosine_similarity(editorial_text, src.cleaned_text[:2500])
            max_src_sem = max(max_src_sem, sem)

        # Channel-history comparison (prevent repetitive topics/angles)
        past = self.db.list_recent_publishes(days=self.config.lookback_days, decisions=["publish"])
        max_chan_sim = 0.0
        similar_jid: Optional[str] = None
        cooldown_violation = False

        cur_entities = set()
        if insight_bundle and insight_bundle.selected_card:
            cur_entities = {e.lower() for e in insight_bundle.selected_card.entities if e}
        cooldown_cutoff = datetime.now(timezone.utc) - timedelta(hours=self.config.entity_cooldown_hours)

        for prev in past:
            if prev["job_id"] == job_id:
                continue
            prev_text = prev.get("script_text") or prev.get("headline") or ""
            sim = self._cosine_similarity(editorial_text, prev_text)
            if sim > max_chan_sim:
                max_chan_sim = sim
                similar_jid = prev["job_id"]

            if cur_entities:
                prev_ents = {str(e).lower() for e in (prev.get("entities") or []) if e}
                overlap = cur_entities & prev_ents
                try:
                    pub_dt = datetime.fromisoformat(str(prev["published_at"]).replace("Z", "+00:00"))
                except Exception:
                    pub_dt = datetime.min.replace(tzinfo=timezone.utc)
                if overlap and pub_dt >= cooldown_cutoff and sim >= 0.35:
                    cooldown_violation = True

        reasons: List[str] = []
        if max_src_overlap > self.config.max_source_ngram_overlap:
            reasons.append(
                f"Script copies too many 4-grams from a source article ({max_src_overlap:.2f} > {self.config.max_source_ngram_overlap:.2f})"
            )
        if max_src_sem > self.config.max_source_semantic_sim:
            reasons.append(
                f"Script semantic similarity to source prose is too high ({max_src_sem:.2f} > {self.config.max_source_semantic_sim:.2f})"
            )
        if max_chan_sim > self.config.max_channel_similarity:
            reasons.append(
                f"Script too closely repeats recent channel upload '{similar_jid}' ({max_chan_sim:.2f} > {self.config.max_channel_similarity:.2f})"
            )
        if cooldown_violation:
            reasons.append(
                f"Primary entity/angle repeated inside {self.config.entity_cooldown_hours}h cooldown window"
            )

        return OriginalityVerdict(
            job_id=job_id,
            passed=len(reasons) == 0,
            source_ngram_overlap=round(max_src_overlap, 3),
            source_semantic_sim=round(max_src_sem, 3),
            max_channel_similarity=round(max_chan_sim, 3),
            similar_past_job_id=similar_jid,
            cooldown_violation=cooldown_violation,
            reasons=reasons,
        )

    def calibrate_thresholds(self) -> Dict[str, Any]:
        """Compute empirical similarity percentiles across existing channel history for threshold tuning."""
        past = self.db.list_recent_publishes(days=self.config.lookback_days)
        sims: List[float] = []
        for i in range(len(past)):
            for j in range(i + 1, len(past)):
                sims.append(self._cosine_similarity(past[i].get("script_text", ""), past[j].get("script_text", "")))
        sims.sort()
        n = len(sims)
        if n == 0:
            return {"pairs_evaluated": 0, "p50": 0.0, "p90": 0.0, "max": 0.0}
        return {
            "pairs_evaluated": n,
            "p50": round(sims[n // 2], 3),
            "p90": round(sims[min(n - 1, int(0.9 * n))], 3),
            "max": round(sims[-1], 3),
        }

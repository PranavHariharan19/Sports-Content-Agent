import difflib
import re
from typing import Dict, List, Optional, Set, Tuple
import uuid

from app.logging_config import get_logger
from schemas.common import CorroborationStatus, FactType, SourceTier
from schemas.facts import ConflictRecord, ExtractedFact
from schemas.sources import StoredSource

logger = get_logger(__name__)

_NEGATION_CONFLICT_RE = re.compile(
    r"\b(?:not|never|no|didn't|did not|doesn't|does not|won't|will not|"
    r"can't|cannot|couldn't|failed to|ruled out|denied|cancelled|canceled)\b",
    re.IGNORECASE,
)

HEDGING_KEYWORDS = {
    "rumor", "rumour", "target", "targets", "negotiating", "negotiation", "talks",
    "linked", "considering", "weighing", "injury", "doubt", "expected", "alleged",
    "could", "might", "bid", "interest",
}

TEMPORAL_KEYWORDS = {"currently", "latest", "record", "now", "recent", "all-time"}


AUTHORITATIVE_TIERS = {SourceTier.TIER_1, SourceTier.TIER_2}


class CorroborationEngine:
    """Evaluates fact corroboration, detects conflicts, enforces trust tiers, and handles hedging."""

    def __init__(self, similarity_threshold: float = 0.70):
        self.similarity_threshold = similarity_threshold

    def are_claims_similar(self, claim1: str, claim2: str) -> float:
        """Measure semantic token similarity between two claims."""
        tokens1 = set(re.findall(r"\b[a-zA-Z0-9]+\b", claim1.lower()))
        tokens2 = set(re.findall(r"\b[a-zA-Z0-9]+\b", claim2.lower()))
        if not tokens1 or not tokens2:
            return 0.0
        return len(tokens1.intersection(tokens2)) / len(tokens1.union(tokens2))

    def detect_conflicts(
        self,
        facts: List[ExtractedFact],
        sources_by_id: Dict[str, StoredSource],
        job_id: str,
    ) -> List[ConflictRecord]:
        """Detect conflicting numbers, scores, dates, or transfer values across independent sources."""
        conflicts: List[ConflictRecord] = []
        n = len(facts)

        for i in range(n):
            for j in range(i + 1, n):
                f1 = facts[i]
                f2 = facts[j]

                # Only compare facts from different sources
                if f1.source_id == f2.source_id:
                    continue

                # Check if claims are talking about the same metric / event
                claim_sim = self.are_claims_similar(f1.claim, f2.claim)
                set_ent1 = {e.lower() for e in f1.normalized_entities}
                set_ent2 = {e.lower() for e in f2.normalized_entities}
                shared_entities = set_ent1.intersection(set_ent2)

                is_same_score = (f1.fact_type == FactType.SCORE and f2.fact_type == FactType.SCORE and bool(shared_entities))
                # Check for same-role/slot contradiction (e.g. disjoint drivers claiming pole position)
                c1_low, c2_low = f1.claim.lower(), f2.claim.lower()
                is_pole_conflict = (
                    ("pole position" in c1_low or "maiden pole" in c1_low)
                    and ("pole position" in c2_low or "maiden pole" in c2_low)
                    and bool(set_ent1)
                    and bool(set_ent2)
                    and not shared_entities
                )
                if not is_pole_conflict and not is_same_score and claim_sim < 0.40:
                    continue

                # Check for numerical / score / value disagreement or pole-sitter disagreement
                val1 = f1.normalized_value or self._extract_key_metric(f1.claim)
                val2 = f2.normalized_value or self._extract_key_metric(f2.claim)

                has_numeric_conflict = bool(val1 and val2 and val1 != val2 and f1.fact_type == f2.fact_type)
                has_polarity_conflict = bool(
                    claim_sim >= 0.45
                    and (bool(_NEGATION_CONFLICT_RE.search(c1_low)) != bool(_NEGATION_CONFLICT_RE.search(c2_low)))
                )
                has_role_swap_conflict = bool(
                    f1.subject and f2.subject and f1.object_entity and f2.object_entity
                    and f1.subject.lower() == f2.object_entity.lower()
                    and f1.object_entity.lower() == f2.subject.lower()
                    and (f1.action or "").lower() == (f2.action or "").lower()
                )
                if has_numeric_conflict or is_pole_conflict or has_polarity_conflict or has_role_swap_conflict:
                    # Found a conflict
                    f1.is_conflicted = True
                    f2.is_conflicted = True
                    f1.corroboration_status = CorroborationStatus.CONFLICTED
                    f2.corroboration_status = CorroborationStatus.CONFLICTED

                    s1 = sources_by_id.get(f1.source_id)
                    s2 = sources_by_id.get(f2.source_id)
                    conflict_id = f"conf_{uuid.uuid4().hex[:8]}"
                    c_val1 = f1.claim if is_pole_conflict else (val1 or f1.claim)
                    c_val2 = f2.claim if is_pole_conflict else (val2 or f2.claim)

                    conflicts.append(
                        ConflictRecord(
                            conflict_id=conflict_id,
                            job_id=job_id,
                            entity_or_topic=", ".join(shared_entities) or ("pole_position" if is_pole_conflict else f1.fact_type.value),
                            fact_ids=[f1.fact_id, f2.fact_id],
                            conflicting_values=[c_val1, c_val2],
                            sources=[s1.domain if s1 else "Source 1", s2.domain if s2 else "Source 2"],
                            resolved=False,
                        )
                    )
                    logger.warning(
                        "Conflict detected for job %s: '%s' vs '%s' (sources: %s vs %s)",
                        job_id,
                        c_val1,
                        c_val2,
                        s1.domain if s1 else "?",
                        s2.domain if s2 else "?",
                    )

        return conflicts

    def _extract_key_metric(self, claim: str) -> Optional[str]:
        """Extract primary score or number from a claim."""
        score_match = re.search(r"\b\d+\s*[-–]\s*\d+\b", claim)
        if score_match:
            return score_match.group(0).replace("–", "-")
        nums = re.findall(r"\b\d+(?:[\.,]\d+)?\b", claim)
        return nums[0] if nums else None

    def evaluate_corroboration(
        self,
        facts: List[ExtractedFact],
        sources_by_id: Dict[str, StoredSource],
    ) -> List[ExtractedFact]:
        """Apply corroboration rules, trust tiers, hedging, and temporal flags."""
        for fact in facts:
            source = sources_by_id.get(fact.source_id)
            if not source:
                fact.corroboration_status = CorroborationStatus.UNVERIFIED
                continue

            # Check for hedging triggers (transfers, injuries, contract speculation)
            claim_lower = fact.claim.lower()
            if fact.fact_type in (FactType.TRANSFER, FactType.INJURY) or any(k in claim_lower for k in HEDGING_KEYWORDS):
                fact.is_hedged = True

            # Check for temporal triggers ("latest", "currently", "record")
            if any(k in claim_lower for k in TEMPORAL_KEYWORDS):
                fact.is_temporal = True

            # If already marked conflicted, keep as conflicted
            if fact.is_conflicted:
                fact.corroboration_status = CorroborationStatus.CONFLICTED
                continue

            # Non-authoritative (Tier 3 / unknown / non-allowlisted) facts can never be promoted
            # or self-corroborated into VERIFIED/REPORTED status.
            if not source.is_allowlisted or source.source_tier not in AUTHORITATIVE_TIERS:
                fact.corroborating_source_ids = [fact.source_id]
                fact.corroboration_status = CorroborationStatus.UNVERIFIED
                fact.requires_attribution = True
                continue

            # Find independent authoritative corroborating sources (Tier 1 & Tier 2 only).
            # Multiple non-syndicated articles from the same domain count as one outlet.
            def _source_key(src: StoredSource) -> str:
                if src.is_syndicated and src.syndication_cluster_id:
                    return f"syn:{src.syndication_cluster_id}"
                return f"dom:{src.domain.lower()}"

            corroborating_sources: Set[str] = {fact.source_id}
            independent_auth_keys: Set[str] = {_source_key(source)}
            has_tier_1 = source.source_tier == SourceTier.TIER_1

            for other_fact in facts:
                if other_fact.fact_id == fact.fact_id or other_fact.source_id == fact.source_id:
                    continue

                # Compare claims
                if self.are_claims_similar(fact.claim, other_fact.claim) >= self.similarity_threshold:
                    other_src = sources_by_id.get(other_fact.source_id)
                    if (
                        other_src
                        and other_src.is_allowlisted
                        and other_src.source_tier in AUTHORITATIVE_TIERS
                    ):
                        key = _source_key(other_src)
                        if key not in independent_auth_keys:
                            independent_auth_keys.add(key)
                            corroborating_sources.add(other_fact.source_id)
                        if other_src.source_tier == SourceTier.TIER_1:
                            has_tier_1 = True

            fact.corroborating_source_ids = list(corroborating_sources)

            # Apply Corroboration Rules (Section 6.4)
            # Rule 1: Backed by 2+ independent authoritative domains OR 1 Tier 1 source -> VERIFIED
            if len(independent_auth_keys) >= 2 or has_tier_1:
                fact.corroboration_status = CorroborationStatus.VERIFIED
                fact.requires_attribution = False
            # Rule 2: Single-source Tier 2 fact -> REPORTED (requires explicit attribution)
            elif source.source_tier == SourceTier.TIER_2:
                fact.corroboration_status = CorroborationStatus.REPORTED
                fact.requires_attribution = True
                fact.attribution_outlet = source.domain
            # Fallback
            else:
                fact.corroboration_status = CorroborationStatus.UNVERIFIED
                fact.requires_attribution = True

        return facts

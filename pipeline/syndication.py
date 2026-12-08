import difflib
import hashlib
import math
import re
from typing import Counter, Dict, List, Optional, Set, Tuple

from app.logging_config import get_logger
from schemas.common import SourceTier
from schemas.sources import StoredSource

logger = get_logger(__name__)

_WIRE_AGENCY_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("reuters", re.compile(r"\b(?:reuters|reporting by\b[^.]{0,60}\breuters|\(reuters\))", re.I)),
    ("ap", re.compile(r"\b(?:associated press|\(ap\)|ap photo|by [^/\n]{2,40}/\s*ap)\b", re.I)),
    ("afp", re.compile(r"\b(?:agence france-presse|\(afp\)|afp)\b", re.I)),
    ("pa", re.compile(r"\b(?:pa media|press association|\(pa\))\b", re.I)),
    ("pti", re.compile(r"\b(?:press trust of india|\(pti\)|pti)\b", re.I)),
    ("ani", re.compile(r"\b(?:\(ani\)|asian news international)\b", re.I)),
)


class SyndicationDeduplicator:
    """Detects syndicated and rewritten wire copy (Reuters, AP, PA, AFP, shared PR).

    Combines 4-gram shingle Jaccard, wire-origin tracing, and semantic token/bigram cosine similarity.
    Syndicated or wire-rewritten articles count as ONE independent source for corroboration.
    """

    def __init__(self, similarity_threshold: float = 0.70, semantic_threshold: float = 0.68):
        self.similarity_threshold = similarity_threshold
        self.semantic_threshold = semantic_threshold

    @staticmethod
    def detect_wire_origin(text: str) -> Optional[str]:
        """Trace canonical news agency origin from lead/byline/dateline cues."""
        lead = (text or "")[:1200]
        for origin, pat in _WIRE_AGENCY_PATTERNS:
            if pat.search(lead):
                return origin
        return None

    @staticmethod
    def _semantic_tokens(text: str) -> Tuple[List[str], List[str]]:
        stop = {
            "the", "a", "an", "in", "on", "at", "to", "for", "of", "and", "or",
            "is", "are", "was", "were", "be", "been", "with", "that", "this",
            "from", "by", "as", "it", "its", "he", "she", "they", "has", "have", "had",
        }
        words = [w for w in re.findall(r"\b[a-z0-9]{2,}\b", (text or "").lower()) if w not in stop]
        bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
        return words, bigrams

    @staticmethod
    def _cosine(a: List[str], b: List[str]) -> float:
        if not a or not b:
            return 0.0
        c1, c2 = Counter(a), Counter(b)
        dot = sum(c1[k] * c2[k] for k in c1.keys() & c2.keys())
        norm1 = math.sqrt(sum(v * v for v in c1.values()))
        norm2 = math.sqrt(sum(v * v for v in c2.values()))
        return (dot / (norm1 * norm2)) if (norm1 > 0 and norm2 > 0) else 0.0

    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """Compute blended unigram + bigram cosine similarity over lead prose."""
        u1, b1 = self._semantic_tokens(" ".join((text1 or "").split()[:350]))
        u2, b2 = self._semantic_tokens(" ".join((text2 or "").split()[:350]))
        uni_sim = self._cosine(u1, u2)
        bi_sim = self._cosine(b1, b2)
        return round((0.65 * uni_sim) + (0.35 * bi_sim), 4)

    def create_shingles(self, text: str, k: int = 4) -> Set[str]:
        """Generate k-gram word shingles for fast near-duplicate matching."""
        words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
        if len(words) < k:
            return {" ".join(words)}
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute max of shingle Jaccard, wire-origin-boosted cosine, and difflib ratio."""
        if not text1 or not text2:
            return 0.0

        shingles1 = self.create_shingles(text1)
        shingles2 = self.create_shingles(text2)

        union = shingles1.union(shingles2)
        if not union:
            return 0.0

        jaccard = len(shingles1.intersection(shingles2)) / len(union)
        sem_sim = self.compute_semantic_similarity(text1, text2)

        # Shared wire agency dateline lowers the semantic rewrite threshold needed to cluster
        w1, w2 = self.detect_wire_origin(text1), self.detect_wire_origin(text2)
        if w1 and w2 and w1 == w2 and sem_sim >= 0.30:
            return max(jaccard, self.similarity_threshold, sem_sim)

        if sem_sim >= self.semantic_threshold:
            return max(jaccard, self.similarity_threshold, sem_sim)

        # If jaccard is borderline (0.55 - 0.75), verify with difflib sample
        if 0.55 <= jaccard <= 0.75:
            sample1 = " ".join(text1.split()[:200])
            sample2 = " ".join(text2.split()[:200])
            seq_ratio = difflib.SequenceMatcher(None, sample1, sample2).ratio()
            return max(jaccard, seq_ratio, sem_sim)

        return max(jaccard, sem_sim * 0.9)

    def deduplicate(self, sources: List[StoredSource]) -> List[StoredSource]:
        """Detect syndicated copies among sources and assign shared syndication_cluster_ids."""
        if len(sources) <= 1:
            return sources

        n = len(sources)
        clusters: List[List[int]] = []  # Indices of sources in each syndication cluster

        for i in range(n):
            matched_cluster: int = -1
            for c_idx, cluster in enumerate(clusters):
                # Check similarity against members of cluster
                sims = [
                    self.compute_similarity(sources[i].cleaned_text, sources[m_idx].cleaned_text)
                    for m_idx in cluster
                ]
                if any(s >= self.similarity_threshold for s in sims):
                    matched_cluster = c_idx
                    break

            if matched_cluster != -1:
                clusters[matched_cluster].append(i)
            else:
                clusters.append([i])

        # Assign syndication metadata to sources
        for cluster in clusters:
            if len(cluster) > 1:
                # Deterministic cluster ID from the sorted URLs
                cluster_urls = sorted(sources[idx].url for idx in cluster)
                syn_id = f"syn_{hashlib.sha256(';'.join(cluster_urls).encode('utf-8')).hexdigest()[:10]}"

                for idx in cluster:
                    sources[idx].is_syndicated = True
                    sources[idx].syndication_cluster_id = syn_id
                logger.info(
                    "Identified syndication cluster %s across %d sources: %s",
                    syn_id,
                    len(cluster),
                    [sources[idx].domain for idx in cluster],
                )
            else:
                sources[cluster[0]].is_syndicated = False
                sources[cluster[0]].syndication_cluster_id = None

        return sources

    @staticmethod
    def count_independent_corroborating_sources(sources: List[StoredSource]) -> int:
        """Calculate the true number of independent authoritative sources after syndication de-duplication.

        Only allowlisted Tier 1 and Tier 2 sources contribute.
        Syndicated articles sharing a syndication_cluster_id, or multiple URLs from the same domain,
        count as ONE independent source.
        """
        authoritative = [
            s for s in sources
            if s.is_allowlisted and s.source_tier in (SourceTier.TIER_1, SourceTier.TIER_2)
        ]
        seen_keys: Set[str] = set()

        for s in authoritative:
            if s.is_syndicated and s.syndication_cluster_id:
                seen_keys.add(f"syn:{s.syndication_cluster_id}")
            else:
                seen_keys.add(f"dom:{s.domain.lower()}")

        return len(seen_keys)

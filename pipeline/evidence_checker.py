import difflib
import re
from typing import Dict, List, Optional, Set, Tuple

from app.logging_config import get_logger
from schemas.facts import ExtractedFact
from schemas.sources import StoredSource

logger = get_logger(__name__)

_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|none|neither|nor|didn't|did not|doesn't|does not|won't|will not|"
    r"can't|cannot|couldn't|failed to|ruled out|denied|cancelled|canceled|without|unbeaten)\b",
    re.IGNORECASE,
)

_NEGATION_STRICT_RE = re.compile(
    r"\b(?:not|never|no|didn't|did not|doesn't|does not|won't|will not|"
    r"can't|cannot|couldn't|failed to|ruled out|denied|cancelled|canceled)\b",
    re.IGNORECASE,
)

_ASYMMETRIC_VERBS = (
    "beat", "defeated", "thrashed", "edged", "overtook", "replaced",
    "signed", "sacked", "dropped", "eliminated", "beaten",
)

COMMON_WORDS = {
    "The", "A", "An", "In", "On", "At", "To", "For", "With", "After", "Before",
    "And", "Or", "He", "She", "They", "It", "Three", "Two", "One", "Match",
    "Race", "Game", "Victory", "Defeat", "Today", "Yesterday", "Sunday",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
}


class DeterministicEvidenceChecker:
    """Deterministic, non-LLM validator that catches fabricated evidence and ungrounded claims."""

    def __init__(self, fuzzy_threshold: float = 0.85):
        self.fuzzy_threshold = fuzzy_threshold

    def normalize_text_for_search(self, text: str) -> str:
        """Strip punctuation and extra whitespace for fuzzy match."""
        return " ".join(re.findall(r"\b[a-zA-Z0-9]+\b", text.lower()))

    def verify_quote_in_source(self, quote: str, source_text: str) -> bool:
        """Verify evidence quote actually appears in the source text."""
        if not quote or not source_text:
            return False

        # 1. Exact substring match
        if quote in source_text:
            return True

        # 2. Normalized whitespace match
        clean_quote = " ".join(quote.split()).lower()
        clean_source = " ".join(source_text.split()).lower()
        if clean_quote in clean_source:
            return True

        # 3. Fuzzy search for short quotes or punctuation variations
        tokens_quote = self.normalize_text_for_search(quote)
        tokens_source = self.normalize_text_for_search(source_text)
        if tokens_quote in tokens_source:
            return True

        # Check best match ratio across source chunks
        q_len = len(tokens_quote)
        if q_len > 15:
            words = tokens_source.split()
            q_words = tokens_quote.split()
            k = len(q_words)
            for i in range(0, max(1, len(words) - k + 1), max(1, k // 2)):
                window = " ".join(words[i : i + k])
                ratio = difflib.SequenceMatcher(None, tokens_quote, window).ratio()
                if ratio >= self.fuzzy_threshold:
                    return True

        return False

    def verify_claim_grounded_in_quote(
        self,
        claim: str,
        quote: str,
        source_text: str = "",
    ) -> Optional[str]:
        """Verify numbers, dates, and proper nouns in claim are strictly present in the quote.

        Allows coreference resolution if full name is present in source text and surname is in quote.
        """
        clean_quote_lower = quote.lower()
        clean_source_lower = source_text.lower() if source_text else clean_quote_lower

        # 1. Check numbers (e.g. scores, lap numbers, ages, prices, ordinals like 74th, 1st)
        claim_numbers = re.findall(r"\b(\d+(?:[\.,]\d+)?)(?:st|nd|rd|th)?\b", claim, re.IGNORECASE)
        quote_numbers = set(re.findall(r"\b(\d+(?:[\.,]\d+)?)(?:st|nd|rd|th)?\b", quote, re.IGNORECASE))
        for num in claim_numbers:
            if num not in quote_numbers:
                return f"Number '{num}' in claim does not appear in evidence quote"

        # 2. Check proper nouns / capitalized names (including CamelCase like McLaren, DeBruyne)
        words_in_claim = re.findall(r"\b[A-Z][A-Za-z]{2,}\b", claim)
        # Exclude first word if it is a common sentence starter or grammatical word
        first_word = words_in_claim[0] if words_in_claim and claim.startswith(words_in_claim[0]) else None

        for pn in words_in_claim:
            if pn in COMMON_WORDS:
                continue
            if pn == first_word and pn.lower() in ("race", "match", "game", "first", "second", "third", "three", "two", "one"):
                continue

            pn_lower = pn.lower()
            if pn_lower in clean_quote_lower:
                continue

            # Coreference check: if proper noun is first name (e.g. "Lewis") and surname ("Hamilton") is in quote
            # and full name is in parent source text, allow coreference
            has_coreference = False
            for other_pn in words_in_claim:
                if other_pn != pn and other_pn.lower() in clean_quote_lower:
                    full_name = f"{pn_lower} {other_pn.lower()}"
                    if full_name in clean_source_lower:
                        has_coreference = True
                        break

            if not has_coreference:
                return f"Proper noun '{pn}' in claim does not appear in evidence quote"

        # 3. Negation / polarity check between claim and evidence quote
        claim_neg = bool(_NEGATION_STRICT_RE.search(claim))
        quote_neg = bool(_NEGATION_STRICT_RE.search(quote))
        if claim_neg != quote_neg:
            return "Polarity mismatch between claim and evidence quote (affirmed vs negated)"

        # 4. Asymmetric directional role-order check (catches "Arsenal beat Chelsea" vs "Chelsea beat Arsenal")
        if len(words_in_claim) >= 2:
            c_low = claim.lower()
            q_low = clean_quote_lower
            entities_ordered = [
                pn for pn in words_in_claim
                if pn not in COMMON_WORDS and pn.lower() in q_low
            ]
            # Deduplicate preserving order
            seen_ents: List[str] = []
            for e in entities_ordered:
                if e.lower() not in seen_ents:
                    seen_ents.append(e.lower())
            if len(seen_ents) >= 2:
                e1, e2 = seen_ents[0], seen_ents[1]
                for verb in _ASYMMETRIC_VERBS:
                    claim_dir = re.search(rf"\b{re.escape(e1)}\b[^.!?]{{0,40}}\b{verb}\b[^.!?]{{0,40}}\b{re.escape(e2)}\b", c_low)
                    if claim_dir:
                        quote_same = re.search(rf"\b{re.escape(e1)}\b[^.!?]{{0,40}}\b{verb}\b[^.!?]{{0,40}}\b{re.escape(e2)}\b", q_low)
                        quote_swapped = re.search(rf"\b{re.escape(e2)}\b[^.!?]{{0,40}}\b{verb}\b[^.!?]{{0,40}}\b{re.escape(e1)}\b", q_low)
                        if quote_swapped and not quote_same:
                            return f"Swapped subject/object roles around '{verb}': '{e1}' vs '{e2}' reversed in evidence quote"

        return None

    def validate_facts(
        self,
        facts: List[ExtractedFact],
        sources_by_id: Dict[str, StoredSource],
    ) -> Tuple[List[ExtractedFact], List[ExtractedFact]]:
        """Validate all candidate facts against their backing source text."""
        passed: List[ExtractedFact] = []
        discarded: List[ExtractedFact] = []

        for fact in facts:
            source = sources_by_id.get(fact.source_id)
            if not source:
                fact.discard_reason = f"Backing source {fact.source_id} not found in database"
                discarded.append(fact)
                continue

            # Check 1: Quote in source
            if not self.verify_quote_in_source(fact.evidence_quote, source.cleaned_text):
                fact.discard_reason = "Evidence quote was not found in stored source text (fabricated quote)"
                logger.warning("Discarded fact %s: quote not in source", fact.fact_id)
                discarded.append(fact)
                continue

            # Check 2: Claim grounded in quote (with source text for coreference)
            grounding_error = self.verify_claim_grounded_in_quote(
                fact.claim,
                fact.evidence_quote,
                source.cleaned_text,
            )
            if grounding_error:
                fact.discard_reason = grounding_error
                logger.warning("Discarded fact %s: %s", fact.fact_id, grounding_error)
                discarded.append(fact)
                continue

            passed.append(fact)

        logger.info("Deterministic evidence check: %d passed, %d discarded", len(passed), len(discarded))
        return passed, discarded

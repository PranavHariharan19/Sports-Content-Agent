"""Policy Gate auditing asset rights, advertiser sensitivity, and YouTube synthetic disclosure."""
import re
from typing import List, Optional
from pydantic import BaseModel, Field

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.media.rights_ledger import RightsLedgerManager
from schemas.common import CorroborationStatus
from schemas.facts import ExtractedFact
from schemas.script import GeneratedScript

logger = get_logger(__name__)

# Sensitive or advertiser-unfriendly patterns requiring manual/human hold or drop
_TRAGEDY_OR_CRISIS_RE = re.compile(
    r"\b(?:died|death|passed away|fatal|killed|cardiac arrest|collapsed on pitch|"
    r"life support|coma|suicide|murder|crash fatality)\b",
    re.IGNORECASE,
)
_ALLEGATION_OR_LEGAL_RE = re.compile(
    r"\b(?:allegedly|arrested|charged with|sexual assault|rape|domestic violence|"
    r"match-fixing|spot-fixing|doping positive|failed drug test|betting scandal|indicted)\b",
    re.IGNORECASE,
)
_GAMBLING_PROMO_RE = re.compile(
    r"\b(?:bet now|place your bet|promo code|odds boost|guaranteed parlay|sportsbook)\b",
    re.IGNORECASE,
)


class PolicyVerdict(BaseModel):
    job_id: str
    passed: bool
    rights_cleared: bool = False
    attributions: List[str] = Field(default_factory=list)
    sensitive_flags: List[str] = Field(default_factory=list)
    contains_synthetic_media: bool = False
    reasons: List[str] = Field(default_factory=list)


class PolicyGate:
    """Enforces license clearance, YouTube advertiser/sensitivity guardrails, and disclosure metadata."""

    def __init__(self, db: DatabaseManager, rights_manager: Optional[RightsLedgerManager] = None):
        self.db = db
        self.rights_manager = rights_manager or RightsLedgerManager(db)

    @staticmethod
    def _requires_synthetic_disclosure(
        voice_used: Optional[str],
        media_providers: List[str],
    ) -> bool:
        """Compute `containsSyntheticMedia` safely for YouTube upload status.

        Per YouTube policy, pure first-party charts + non-impersonating AI audio narration
        usually does not fake a real event/person; however, if neural TTS is paired with
        photographic/manipulated depictions of real athletes/events, mark True conservatively
        (disclosure does NOT hurt monetization, whereas non-disclosure of realistic AI risks enforcement).
        """
        v_low = (voice_used or "").lower()
        has_neural_tts = any(tag in v_low for tag in ("azure:", "neural", "edge", "piper:", "kokoro"))
        has_real_photos = any(p in ("wikimedia", "pexels", "pixabay", "openverse") for p in media_providers)
        return bool(has_neural_tts and has_real_photos)

    def evaluate(
        self,
        job_id: str,
        headline: str,
        script: GeneratedScript,
        facts: List[ExtractedFact],
        voice_used: Optional[str] = None,
    ) -> PolicyVerdict:
        """Audit rights ledger, content sensitivity, and synthetic disclosure requirements."""
        reasons: List[str] = []
        sensitive_flags: List[str] = []

        # 1. Rights & licence ledger audit
        rights_audit = self.rights_manager.audit_job_rights(job_id)
        if not rights_audit["cleared"]:
            reasons.extend(rights_audit["reasons"])

        # 2. Topic & script sensitivity screening
        full_text = f"{headline} " + " ".join(b.spoken_text for b in script.beats)
        if _TRAGEDY_OR_CRISIS_RE.search(full_text):
            sensitive_flags.append("tragedy_or_medical_crisis")
            # Block unless every tragic claim is corroborated by Tier-1 / multi-source verified facts
            tier1_verified = any(f.corroboration_status == CorroborationStatus.VERIFIED for f in facts)
            if not tier1_verified:
                reasons.append("Unconfirmed tragedy/medical crisis topic blocked for autonomous upload")
            else:
                reasons.append("Sensitive tragedy/medical topic held for human review (advertiser suitability)")

        if _ALLEGATION_OR_LEGAL_RE.search(full_text):
            sensitive_flags.append("unproven_allegation_or_criminal_legal")
            reasons.append("Criminal, doping, or misconduct allegation topic blocked for autonomous publishing")

        if _GAMBLING_PROMO_RE.search(full_text):
            sensitive_flags.append("betting_solicitation")
            reasons.append("Gambling/betting promotional language detected")

        # 3. Script ground-truth approval / linting gate
        if not script.lint_passed or not script.all_supported:
            reasons.append("Script did not pass deterministic lint and independent verification")

        # 4. Synthetic disclosure determination
        media_assets = self.db.get_media_assets_for_job(job_id)
        providers = [a.source_provider for a in media_assets]
        synthetic_flag = self._requires_synthetic_disclosure(voice_used=voice_used, media_providers=providers)

        return PolicyVerdict(
            job_id=job_id,
            passed=len(reasons) == 0,
            rights_cleared=bool(rights_audit["cleared"]),
            attributions=list(rights_audit.get("attributions") or []),
            sensitive_flags=sensitive_flags,
            contains_synthetic_media=synthetic_flag,
            reasons=reasons,
        )

"""Publish Decision Engine deciding PUBLISH vs HOLD vs DROP with daily caps."""
from datetime import datetime, timezone
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.originality_gate import OriginalityVerdict
from pipeline.policy_gate import PolicyVerdict
from pipeline.state_machine import PipelineStateMachine
from schemas.common import JobStatus
from schemas.insights import InsightBundle
from schemas.script import BeatType, GeneratedScript

logger = get_logger(__name__)


class DecisionAction(str, Enum):
    PUBLISH = "publish"
    HOLD = "hold"
    DROP = "drop"


class PublishDecisionResult(BaseModel):
    job_id: str
    decision: DecisionAction
    reasons: List[str] = Field(default_factory=list)
    contains_synthetic_media: bool = False
    daily_publishes_used: int = 0
    max_daily_publishes: int = 1
    dry_run: bool = True


class PublishDecisionEngine:
    """Autonomously decides whether a finished short publishes, holds, or drops."""

    def __init__(
        self,
        db: DatabaseManager,
        state_machine: Optional[PipelineStateMachine] = None,
        max_daily_publishes: int = 1,
        dry_run: bool = True,
    ):
        self.db = db
        self.state_machine = state_machine or PipelineStateMachine(db)
        self.max_daily_publishes = max(0, max_daily_publishes)
        self.dry_run = dry_run

    def evaluate_and_record(
        self,
        job_id: str,
        sport: str,
        script: GeneratedScript,
        insight_bundle: InsightBundle,
        originality: OriginalityVerdict,
        policy: PolicyVerdict,
        youtube_video_id: Optional[str] = None,
    ) -> PublishDecisionResult:
        """Apply Insight, Originality, Policy, and Daily Budget rules to emit PUBLISH / HOLD / DROP."""
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        used_today = self.db.count_publishes_since(today_start)

        reasons: List[str] = []
        decision = DecisionAction.PUBLISH

        if not insight_bundle.passed_threshold:
            decision = DecisionAction.DROP
            reasons.append(insight_bundle.drop_reason or "Insight score below autonomous threshold")
        elif not originality.passed:
            decision = DecisionAction.DROP
            reasons.extend(originality.reasons)
        elif not policy.passed:
            # Sensitive topics or clear legal blocks -> DROP if allegations/rights invalid, HOLD otherwise
            if policy.sensitive_flags or not policy.rights_cleared:
                decision = DecisionAction.DROP if not policy.rights_cleared or "unproven_allegation_or_criminal_legal" in policy.sensitive_flags else DecisionAction.HOLD
            else:
                decision = DecisionAction.HOLD
            reasons.extend(policy.reasons)
        elif used_today >= self.max_daily_publishes:
            decision = DecisionAction.HOLD
            reasons.append(
                f"Daily publish budget reached ({used_today}/{self.max_daily_publishes}); holding in queue"
            )
        else:
            reasons.append("Cleared insights, originality, rights, policy, and daily budget checks")

        script_text = " ".join(b.spoken_text for b in script.beats if b.beat_type != BeatType.CTA)
        entities = insight_bundle.selected_card.entities if insight_bundle.selected_card else []
        ins_type = insight_bundle.selected_card.insight_type.value if insight_bundle.selected_card else None

        self.db.record_publish_history(
            {
                "job_id": job_id,
                "sport": sport,
                "format_id": script.format_id,
                "headline": script.headline,
                "script_text": script_text,
                "entities": entities,
                "insight_type": ins_type,
                "decision": decision.value,
                "reason": "; ".join(reasons),
                "contains_synthetic_media": policy.contains_synthetic_media,
                "youtube_video_id": youtube_video_id,
            }
        )

        target_status = {
            DecisionAction.PUBLISH: JobStatus.POLICY_CLEARED,
            DecisionAction.HOLD: JobStatus.HELD,
            DecisionAction.DROP: JobStatus.DROPPED,
        }[decision]
        self.state_machine.transition_job(job_id=job_id, target_status=target_status, allow_rerun=True)

        logger.info(
            "Publish decision for job %s: %s (budget=%d/%d, synthetic=%s)",
            job_id,
            decision.value.upper(),
            used_today,
            self.max_daily_publishes,
            policy.contains_synthetic_media,
        )

        return PublishDecisionResult(
            job_id=job_id,
            decision=decision,
            reasons=reasons,
            contains_synthetic_media=policy.contains_synthetic_media,
            daily_publishes_used=used_today,
            max_daily_publishes=self.max_daily_publishes,
            dry_run=self.dry_run,
        )

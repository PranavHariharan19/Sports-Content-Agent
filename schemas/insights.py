"""Schemas for computed analytical insights and data-driven format routing."""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class InsightType(str, Enum):
    COMPARISON = "comparison"
    STREAK = "streak"
    RECORD = "record"
    SCENARIO = "scenario"
    TACTICS_DELTA = "tactics_delta"
    RUMOUR_FIT = "rumour_fit"


class FormatId(str, Enum):
    STAT_DEEP_DIVE = "stat_deep_dive"
    RULE_EXPLAINER = "rule_explainer"
    TACTICS_DIAGRAM = "tactics_diagram"
    PREDICTION_SCORECARD = "prediction_scorecard"
    RUMOUR_CHECK = "rumour_check"


class InsightCard(BaseModel):
    insight_id: str
    job_id: str
    insight_type: InsightType
    headline: str
    summary: str
    surprise_score: float = Field(ge=0.0, le=100.0)
    recommended_format: FormatId
    provenance: Dict[str, Any] = Field(default_factory=dict)
    metrics: Dict[str, Any] = Field(default_factory=dict)
    entities: List[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class InsightBundle(BaseModel):
    job_id: str
    sport: str
    cards: List[InsightCard] = Field(default_factory=list)
    max_surprise_score: float = 0.0
    selected_card: Optional[InsightCard] = None
    recommended_format: FormatId = FormatId.STAT_DEEP_DIVE
    passed_threshold: bool = False
    drop_reason: Optional[str] = None


class FormatRouteSpec(BaseModel):
    format_id: FormatId
    editorial_angle: str
    guidance_prompt: str
    visual_mode: str  # chart_bar | chart_timeline | diagram_tactical | scorecard_table | split_comparison
    motion_profile: str  # clean_cut | vertical_pan | subtle_drift | static_hud
    cta_text: str
    min_words: int = 80
    max_words: int = 120

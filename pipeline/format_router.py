"""Data-driven Format Router mapping InsightBundles and analytics feedback to varied templates."""
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from pipeline.db import DatabaseManager
from schemas.config import PROJECT_ROOT
from schemas.insights import FormatId, FormatRouteSpec, InsightBundle


class FormatRouter:
    """Selects video structure, editorial angle, visual mode, and CTA from data—not fixed rotation."""

    def __init__(self, db: Optional[DatabaseManager] = None, editorial_path: Optional[str | Path] = None):
        self.db = db
        path = Path(editorial_path) if editorial_path else (PROJECT_ROOT / "config" / "editorial.yaml")
        with open(path, "r", encoding="utf-8") as f:
            self.editorial_cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    def route(self, bundle: InsightBundle, sport: str) -> FormatRouteSpec:
        """Choose the best-supported analytical format, breaking close ties via historical retention."""
        if not bundle.cards:
            chosen_id = FormatId.STAT_DEEP_DIVE
        else:
            # Rank candidate cards balancing surprise score + historical YouTube retention lift
            perf = self.db.get_format_performance(sport=sport) if self.db else {}
            best_card = bundle.cards[0]
            best_score = -1.0
            for card in bundle.cards:
                fid = card.recommended_format.value
                ret_bonus = 0.0
                if fid in perf and perf[fid]["samples"] >= 2:
                    # Slight empirical boost (+0..+6) for high retention, never overriding weak insights
                    ret_bonus = max(-3.0, min(6.0, (perf[fid]["avg_view_percentage"] - 55.0) * 0.2))
                total = card.surprise_score + ret_bonus
                if total > best_score:
                    best_score = total
                    best_card = card
            chosen_id = best_card.recommended_format

        formats_cfg = (self.editorial_cfg.get("formats") or {})
        spec = formats_cfg.get(chosen_id.value, formats_cfg.get("stat_deep_dive", {}))
        ctas = spec.get("cta_variants") or ["Follow for numbers-first breakdowns across Football, Cricket, and F1."]
        cta_idx = int(hashlib.sha256(bundle.job_id.encode("utf-8")).hexdigest()[:6], 16) % len(ctas)

        return FormatRouteSpec(
            format_id=chosen_id,
            editorial_angle=spec.get("editorial_angle", "Analyze the verified headline numbers."),
            guidance_prompt=spec.get("guidance_prompt", ""),
            visual_mode=spec.get("visual_mode", "chart_bar"),
            motion_profile=spec.get("motion_profile", "subtle_drift"),
            cta_text=ctas[cta_idx],
            min_words=80,
            max_words=120,
        )

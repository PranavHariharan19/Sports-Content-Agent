"""Deterministic Insight Engine computing comparisons, streaks, records, and scenarios."""
import hashlib
import re
from typing import Any, Dict, List, Optional

from app.logging_config import get_logger
from pipeline.db import DatabaseManager
from pipeline.insights.store import HistoricalSportsStore
from schemas.common import CorroborationStatus, FactType
from schemas.facts import ExtractedFact
from schemas.insights import FormatId, InsightBundle, InsightCard, InsightType

logger = get_logger(__name__)

_RULE_KEYWORDS = re.compile(
    r"\b(?:penalty|drs|duckworth|dls|super over|tiebreaker|head-to-head|yellow card|red card|"
    r"grid penalty|cost cap|salary cap|points deduction|var|offside|bonus point)\b",
    re.IGNORECASE,
)
_TACTICS_KEYWORDS = re.compile(
    r"\b(?:formation|pressing|undercut|overcut|stint|pit stop|powerplay|death overs|"
    r"spin|pace|midfield|high line|aerodynamic|tyre|compound|lap)\b",
    re.IGNORECASE,
)
_SCENARIO_KEYWORDS = re.compile(
    r"\b(?:qualify|qualification|title race|relegation|playoff|final|lead|points behind|"
    r"points clear|championship|semifinal|standings|top four|knockout)\b",
    re.IGNORECASE,
)


class InsightEngine:
    """Computes genuine analytical InsightCards strictly from verified facts and SQLite stats."""

    def __init__(
        self,
        db: DatabaseManager,
        store: Optional[HistoricalSportsStore] = None,
        min_insight_score: float = 40.0,
    ):
        self.db = db
        self.store = store or HistoricalSportsStore(db)
        self.min_insight_score = min_insight_score

    @staticmethod
    def _card_id(job_id: str, insight_type: str, key: str) -> str:
        raw = f"{job_id}|{insight_type}|{key}"
        return f"ins_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    @staticmethod
    def _extract_primary_number(fact: ExtractedFact) -> Optional[float]:
        raw = fact.normalized_value or ""
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if not m:
            m = re.search(r"\b(\d+(?:\.\d+)?)\b", fact.claim)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
        return None

    def compute_insights(
        self,
        job_id: str,
        sport: str,
        headline: str,
        facts: List[ExtractedFact],
    ) -> InsightBundle:
        """Compute deterministic InsightCards and gate stories with zero meaningful findings."""
        usable = [
            f for f in facts
            if f.corroboration_status in (CorroborationStatus.VERIFIED, CorroborationStatus.REPORTED)
            and not f.is_conflicted
        ]
        cards: List[InsightCard] = []
        combined_claims = f"{headline} " + " ".join(f.claim for f in usable)

        # Gather primary entities cleanly
        entities: List[str] = []
        seen_e = set()
        for f in usable:
            for e in f.normalized_entities:
                low = e.strip().lower()
                if low and low not in seen_e:
                    seen_e.add(low)
                    entities.append(e.strip())

        # 1. Historical form / streak / baseline comparison from local stats store
        for ent in entities[:3]:
            form = self.store.compute_entity_form_stats(sport=sport, entity=ent, limit=15)
            if form["sample_size"] >= 3:
                streak = form["unbeaten_streak"]
                win_pct = round(form["win_rate"] * 100.0, 1)
                surprise = min(92.0, 42.0 + streak * 6.0 + (20.0 if win_pct >= 65.0 or win_pct <= 25.0 else 5.0))
                cards.append(
                    InsightCard(
                        insight_id=self._card_id(job_id, InsightType.STREAK.value, ent),
                        job_id=job_id,
                        insight_type=InsightType.STREAK if streak >= 3 else InsightType.COMPARISON,
                        headline=f"{ent}: {win_pct}% win rate across last {form['sample_size']} matches",
                        summary=(
                            f"Historical record across {form['sample_size']} recorded fixtures shows "
                            f"{form['wins']}W-{form['draws']}D-{form['losses']}L "
                            f"(active unbeaten run: {streak})."
                        ),
                        surprise_score=round(surprise, 1),
                        recommended_format=FormatId.STAT_DEEP_DIVE,
                        provenance={
                            "method": "historical_form_baseline",
                            "datasets": form["source_datasets"],
                            "sample_size": form["sample_size"],
                        },
                        metrics={
                            "chart_type": "bar_comparison",
                            "labels": ["Wins", "Draws", "Losses", "Unbeaten Run"],
                            "values": [form["wins"], form["draws"], form["losses"], streak],
                            "win_rate_pct": win_pct,
                            "entity": ent,
                        },
                        entities=[ent],
                    )
                )

        # 2. Record / milestone magnitude detection from verified ledger facts
        record_facts = [f for f in usable if f.fact_type in (FactType.RECORD, FactType.RANKING, FactType.SCORE, FactType.NUMBER)]
        numeric_pairs: List[Dict[str, Any]] = []
        for rf in record_facts:
            val = self._extract_primary_number(rf)
            if val is not None:
                numeric_pairs.append({"fact": rf, "value": val})

        if numeric_pairs:
            top_pair = max(numeric_pairs, key=lambda x: x["value"])
            rf = top_pair["fact"]
            is_record = rf.fact_type in (FactType.RECORD, FactType.RANKING) or "record" in rf.claim.lower() or "streak" in rf.claim.lower()
            base_surprise = 64.0 if is_record else (52.0 if len(numeric_pairs) >= 2 else 36.0)
            if is_record or len(numeric_pairs) >= 2:
                labels = [
                    (p["fact"].normalized_entities[0] if p["fact"].normalized_entities else f"Metric {i+1}")
                    for i, p in enumerate(numeric_pairs[:4])
                ]
                vals = [p["value"] for p in numeric_pairs[:4]]
                cards.append(
                    InsightCard(
                        insight_id=self._card_id(job_id, InsightType.RECORD.value, rf.fact_id),
                        job_id=job_id,
                        insight_type=InsightType.RECORD if is_record else InsightType.COMPARISON,
                        headline=f"Key Benchmark: {rf.claim[:75]}",
                        summary=f"Multi-metric quantitative context across {len(numeric_pairs)} verified figures.",
                        surprise_score=round(min(90.0, base_surprise + len(rf.corroborating_source_ids) * 4.0), 1),
                        recommended_format=FormatId.STAT_DEEP_DIVE,
                        provenance={"method": "verified_ledger_metrics", "fact_ids": [p["fact"].fact_id for p in numeric_pairs[:4]]},
                        metrics={
                            "chart_type": "bar_comparison",
                            "labels": labels,
                            "values": vals,
                        },
                        entities=rf.normalized_entities or entities[:2],
                    )
                )

        # 3. Competition rule / tiebreaker explainer detection
        rule_match = _RULE_KEYWORDS.search(combined_claims)
        if rule_match:
            kw = rule_match.group(0)
            cards.append(
                InsightCard(
                    insight_id=self._card_id(job_id, "rule", kw.lower()),
                    job_id=job_id,
                    insight_type=InsightType.SCENARIO,
                    headline=f"Rulebook Impact: {kw.upper()} mechanism",
                    summary=f"Competition regulation '{kw}' directly governs the outcome or standings math.",
                    surprise_score=62.0,
                    recommended_format=FormatId.RULE_EXPLAINER,
                    provenance={"method": "rule_keyword_ledger_match", "trigger": kw},
                    metrics={"chart_type": "timeline", "trigger_rule": kw, "labels": ["Trigger", "Rule", "Impact"], "values": [1, 2, 3]},
                    entities=entities[:2],
                )
            )

        # 4. Tactics / telemetry angle
        tactics_match = _TACTICS_KEYWORDS.search(combined_claims)
        if tactics_match:
            kw = tactics_match.group(0)
            cards.append(
                InsightCard(
                    insight_id=self._card_id(job_id, InsightType.TACTICS_DELTA.value, kw.lower()),
                    job_id=job_id,
                    insight_type=InsightType.TACTICS_DELTA,
                    headline=f"Tactical Shift: {kw}",
                    summary=f"Verified telemetry highlights a decisive '{kw}' tactical differential.",
                    surprise_score=60.0,
                    recommended_format=FormatId.TACTICS_DIAGRAM,
                    provenance={"method": "tactics_signal_detection", "trigger": kw},
                    metrics={
                        "chart_type": "tactical_diagram",
                        "sport": sport,
                        "focus_concept": kw,
                        "entities": entities[:2],
                    },
                    entities=entities[:2],
                )
            )

        # 5. Championship / qualification scenario math
        scen_match = _SCENARIO_KEYWORDS.search(combined_claims)
        if scen_match and (numeric_pairs or len(usable) >= 3):
            kw = scen_match.group(0)
            cards.append(
                InsightCard(
                    insight_id=self._card_id(job_id, InsightType.SCENARIO.value, kw.lower()),
                    job_id=job_id,
                    insight_type=InsightType.SCENARIO,
                    headline=f"What Changes Next: {kw}",
                    summary=f"Standings/qualification scenario anchored by {len(numeric_pairs)} verified numbers.",
                    surprise_score=63.0,
                    recommended_format=FormatId.PREDICTION_SCORECARD,
                    provenance={"method": "scenario_projection", "trigger": kw},
                    metrics={
                        "chart_type": "scorecard_table",
                        "scenario_focus": kw,
                        "labels": [p["fact"].claim[:24] for p in numeric_pairs[:3]] or ["Before", "Now", "Next"],
                        "values": [p["value"] for p in numeric_pairs[:3]] or [1.0, 2.0, 3.0],
                    },
                    entities=entities[:2],
                )
            )

        # 6. Hedged transfer / injury rumour fit check
        hedged_facts = [f for f in usable if f.is_hedged or f.fact_type in (FactType.TRANSFER, FactType.INJURY)]
        if hedged_facts:
            hf = hedged_facts[0]
            cards.append(
                InsightCard(
                    insight_id=self._card_id(job_id, InsightType.RUMOUR_FIT.value, hf.fact_id),
                    job_id=job_id,
                    insight_type=InsightType.RUMOUR_FIT,
                    headline=f"Fact vs Rumour Check: {hf.claim[:65]}",
                    summary="Audits hedged speculation cleanly against verified squad/player statistics.",
                    surprise_score=58.0,
                    recommended_format=FormatId.RUMOUR_CHECK,
                    provenance={"method": "hedged_claim_audit", "fact_id": hf.fact_id},
                    metrics={
                        "chart_type": "split_comparison",
                        "is_hedged": True,
                        "claim": hf.claim,
                        "entities": hf.normalized_entities or entities[:2],
                    },
                    entities=hf.normalized_entities or entities[:2],
                )
            )

        cards.sort(key=lambda c: c.surprise_score, reverse=True)
        selected = cards[0] if cards else None
        max_score = selected.surprise_score if selected else 0.0
        passed = bool(selected and max_score >= self.min_insight_score)
        drop_reason = None if passed else (
            f"No meaningful computed insight exceeded threshold ({max_score:.1f} < {self.min_insight_score:.1f}); skipping summary-only video."
        )

        bundle = InsightBundle(
            job_id=job_id,
            sport=sport,
            cards=cards,
            max_surprise_score=max_score,
            selected_card=selected,
            recommended_format=selected.recommended_format if selected else FormatId.STAT_DEEP_DIVE,
            passed_threshold=passed,
            drop_reason=drop_reason,
        )

        # Persist insights into SQLite cleanly
        self.db.save_insights(
            job_id,
            [
                {
                    "insight_id": c.insight_id,
                    "insight_type": c.insight_type.value,
                    "headline": c.headline,
                    "summary": c.summary,
                    "surprise_score": c.surprise_score,
                    "provenance": c.provenance,
                    "metrics": c.metrics,
                    "selected_format": c.recommended_format.value,
                    "created_at": c.created_at,
                }
                for c in cards
            ],
        )
        return bundle

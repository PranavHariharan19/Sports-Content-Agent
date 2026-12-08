from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional
import uuid

from app.logging_config import get_logger
from llm.router import LLMRouter
from schemas.common import CorroborationStatus
from schemas.facts import ExtractedFact
from schemas.llm import LLMRequest
from schemas.script import BeatType, GeneratedScript, ScriptBeat

logger = get_logger(__name__)

DEFAULT_CTA_TEXT = "Enjoyed this update? Hit like and subscribe for daily sports shorts!"

SYSTEM_PROMPT = """You are a professional sports video scriptwriter producing punchy, factual YouTube Shorts scripts.
CRITICAL ANTI-HALLUCINATION & STYLE RULES:
1. Use ONLY the provided verified facts below. NEVER use outside memory or invent any entity, number, date, score, or rumor.
2. Structure: Hook (first 2 seconds) -> 3-5 factual beats covering the core headline event first, then supporting verified facts -> Closing line. (A like-and-subscribe CTA beat is appended automatically afterwards, so do NOT write your own subscribe line.)
3. Word count: 75 to 110 editorial words total (so with the short CTA, the full short stays 80 to 120 words / ~30-45 seconds). Do not stop at a 50-word fragment when enough verified facts exist.
4. Every beat making a factual claim MUST set is_factual=true and cite its backing fact_ids in cited_fact_ids. Every claim, timeframe, and detail in a factual beat must be directly stated in its cited Evidence quote(s). NEVER invent fan/competitor reactions (e.g. 'stunning fans'), unstated timelines (e.g. 'earlier in the weekend'), or speculative action verbs unless present in the quote.
5. NATURAL YOUTUBE SHORTS NARRATION: Write clear, punchy, broadcast-style spoken narration. DO NOT cite web domains or news outlets in the spoken lines (e.g. NEVER say 'According to skysports.com', 'as reported by bbc.co.uk', or recite outlet URLs). State match events, scores, quotes, and action directly.
6. HEDGING: If a fact is marked HEDGED (such as transfer speculation or injury doubts), use natural spoken hedging like 'reports indicate' or 'sources suggest' without reciting web domains.
7. Any beat with is_factual=false (hooks, transitions, closing lines) MUST NOT introduce any new entity, number, date, or claim.
8. Tone: Crisp, engaging, conversational, strictly truthful without embellishment.
"""

SCRIPT_PROMPT_TEMPLATE = """Write a 30-45 second YouTube Short script about: "{headline}".

Target word count: 80 - 120 words total.

AVAILABLE GROUND-TRUTH FACTS (Cite using fact_id):
{facts_list}

Output a JSON object with this exact schema:
{{
  "beats": [
    {{
      "beat_id": 1,
      "beat_type": "hook" | "factual_beat" | "closing",
      "spoken_text": "Spoken sentence here.",
      "is_factual": true | false,
      "cited_fact_ids": ["fact_id_1"]
    }}
  ]
}}
"""


class ScriptGenerator:
    """Generates structured, constrained video scripts strictly citing ledger facts."""

    def __init__(self, llm_router: LLMRouter):
        self.router = llm_router

    def _format_facts_for_prompt(
        self,
        facts: List[ExtractedFact],
        single_source_policy: str = "allow",
    ) -> str:
        lines: List[str] = []
        for f in facts:
            # Exclude unverified or conflicted facts
            if f.corroboration_status in (CorroborationStatus.UNVERIFIED, CorroborationStatus.CONFLICTED):
                continue

            if single_source_policy == "exclude" and f.corroboration_status == CorroborationStatus.REPORTED:
                continue

            notes: List[str] = []
            if f.is_hedged:
                notes.append("HEDGED: state with hedging like 'reports indicate'")
            if (
                single_source_policy == "require_spoken_attribution"
                and f.requires_attribution
                and f.attribution_outlet
            ):
                notes.append(f"ATTRIBUTION REQUIRED: explicitly name '{f.attribution_outlet.split('.')[0]}' in spoken text")

            attr_note = f" ({'; '.join(notes)})" if notes else ""
            lines.append(
                f"- [{f.fact_id}] {f.claim}{attr_note}\n"
                f"  Evidence quote: \"{f.evidence_quote}\""
            )
        return "\n".join(lines)

    async def generate_script(
        self,
        job_id: str,
        headline: str,
        facts: List[ExtractedFact],
        model: Optional[str] = None,
        retry_feedback: Optional[str] = None,
        single_source_policy: str = "allow",
        format_id: str = "stat_deep_dive",
        editorial_guidance: Optional[str] = None,
    ) -> GeneratedScript:
        """Draft a constrained structured script based exclusively on verified facts."""
        allowed_statuses = (
            (CorroborationStatus.VERIFIED,)
            if single_source_policy == "exclude"
            else (CorroborationStatus.VERIFIED, CorroborationStatus.REPORTED)
        )
        usable_facts = [
            f for f in facts
            if f.corroboration_status in allowed_statuses
            and not f.is_conflicted
        ]

        if len(usable_facts) < 2:
            raise ValueError(f"Insufficient usable facts ({len(usable_facts)}) to generate script for job {job_id}")

        facts_text = self._format_facts_for_prompt(usable_facts, single_source_policy=single_source_policy)
        prompt = SCRIPT_PROMPT_TEMPLATE.format(headline=headline, facts_list=facts_text)
        if editorial_guidance:
            prompt += f"\n\nFORMAT & ANALYTICAL DIRECTION ({format_id}):\n{editorial_guidance}"
        if retry_feedback:
            prompt += (
                "\n\nREVISION REQUIRED — FIX THESE VERIFICATION ISSUES WITHOUT ADDING ANY NEW DETAILS:\n"
                f"{retry_feedback}\n"
                "Rewrite offending beats strictly using only exact claims backed by their cited Evidence quotes."
            )

        request = LLMRequest(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            model=model,
            require_autonomous_eligible=True,
            temperature=0.0,
            response_schema={
                "type": "object",
                "properties": {
                    "beats": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "beat_id": {"type": "integer"},
                                "beat_type": {"type": "string"},
                                "spoken_text": {"type": "string"},
                                "is_factual": {"type": "boolean"},
                                "cited_fact_ids": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["beat_id", "beat_type", "spoken_text", "is_factual", "cited_fact_ids"],
                        },
                    }
                },
                "required": ["beats"],
            },
        )

        response = await self.router.generate(request)
        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text[7:]
        if raw_text.startswith("```"):
            raw_text = raw_text[3:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]
        raw_text = raw_text.strip()

        data = json.loads(raw_text)
        beats_data = data.get("beats", [])

        beats: List[ScriptBeat] = []
        for b in beats_data:
            raw_type = b.get("beat_type", "factual_beat").lower()
            try:
                b_type = BeatType(raw_type)
            except ValueError:
                b_type = BeatType.FACTUAL_BEAT

            beat = ScriptBeat(
                beat_id=int(b.get("beat_id", len(beats) + 1)),
                beat_type=b_type,
                spoken_text=b.get("spoken_text", "").strip(),
                is_factual=bool(b.get("is_factual", True)),
                cited_fact_ids=b.get("cited_fact_ids", []),
            )
            beats.append(beat)

        # Ensure every script ends with a dedicated non-factual Like & Subscribe CTA beat
        has_cta = False
        for b in beats:
            lowered = b.spoken_text.lower()
            if b.beat_type == BeatType.CTA or ("like" in lowered and "subscribe" in lowered and not b.is_factual):
                b.beat_type = BeatType.CTA
                b.is_factual = False
                has_cta = True
        if not has_cta:
            next_id = max((b.beat_id for b in beats), default=0) + 1
            beats.append(
                ScriptBeat(
                    beat_id=next_id,
                    beat_type=BeatType.CTA,
                    spoken_text=DEFAULT_CTA_TEXT,
                    is_factual=False,
                    cited_fact_ids=[],
                )
            )

        script_id = f"scr_{uuid.uuid4().hex[:10]}"
        return GeneratedScript(
            script_id=script_id,
            job_id=job_id,
            headline=headline,
            beats=beats,
            model_used=response.model,
            writer_family=response.model_family,
            format_id=format_id,
        )

"""Media Rights & License Ledger normalizing commercial eligibility per visual asset."""
import hashlib
from typing import Any, Dict, List, Optional
import uuid

from app.logging_config import get_logger
from pipeline.db import DatabaseManager

logger = get_logger(__name__)

# Normalized license evaluation rules
COMMERCIAL_FREE_LICENSES = {
    "CC0",
    "CC0 1.0",
    "PD",
    "PUBLIC DOMAIN",
    "PEXELS-LICENSE",
    "PIXABAY-LICENSE",
    "FIRSTPARTY-DATAGRAPHIC",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "CC BY 3.0",
    "CC BY 4.0",
}


class RightsLedgerManager:
    """Evaluates, normalizes, and stores per-asset license and attribution records."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    @staticmethod
    def normalize_license(
        provider: str,
        raw_license: Optional[str] = None,
        source_url: Optional[str] = None,
        attribution: Optional[str] = None,
        depicts_identifiable_person: bool = False,
    ) -> Dict[str, Any]:
        """Classify license commercial usability, attribution obligation, and ShareAlike risk."""
        prov = (provider or "").strip().lower()
        lic = (raw_license or "").strip()
        lic_up = lic.upper()

        if prov in ("pil_stat_card", "pil_cta_card", "first_party_chart") or "firstparty" in lic_up:
            return {
                "license_spdx": "FirstParty-DataGraphic",
                "commercial_allowed": True,
                "attribution_required": False,
                "attribution_text": attribution or "Sports Content Studio First-Party Graphic",
                "share_alike": False,
                "depicts_identifiable_person": False,
            }

        if prov == "pexels":
            return {
                "license_spdx": "Pexels-License",
                "commercial_allowed": True,
                "attribution_required": False,
                "attribution_text": attribution or "Photo from Pexels",
                "share_alike": False,
                "depicts_identifiable_person": depicts_identifiable_person,
            }

        if prov == "pixabay":
            return {
                "license_spdx": "Pixabay-License",
                "commercial_allowed": True,
                "attribution_required": False,
                "attribution_text": attribution or "Image from Pixabay",
                "share_alike": False,
                "depicts_identifiable_person": depicts_identifiable_person,
            }

        # Wikimedia Commons / external Creative Commons parsing
        has_nc = "-NC" in lic_up or "NONCOMMERCIAL" in lic_up or "NON-COMMERCIAL" in lic_up
        has_nd = "-ND" in lic_up or "NODERIVS" in lic_up
        has_sa = "-SA" in lic_up or "SHAREALIKE" in lic_up or "BY-SA" in lic_up

        if "CC0" in lic_up or "PUBLIC DOMAIN" in lic_up or lic_up == "PD":
            return {
                "license_spdx": lic or "CC0-1.0",
                "commercial_allowed": True,
                "attribution_required": False,
                "attribution_text": attribution or source_url or "Public Domain",
                "share_alike": False,
                "depicts_identifiable_person": depicts_identifiable_person,
            }

        if has_nc or has_nd:
            return {
                "license_spdx": lic or "RESTRICTED-LICENSE",
                "commercial_allowed": False,
                "attribution_required": True,
                "attribution_text": attribution or source_url or "Restricted license",
                "share_alike": has_sa,
                "depicts_identifiable_person": depicts_identifiable_person,
            }

        if "CC BY" in lic_up or "CC-BY" in lic_up:
            # ShareAlike imposes viral licensing obligations on adapted composite works -> flagged for PolicyGate
            return {
                "license_spdx": lic,
                "commercial_allowed": not has_sa,
                "attribution_required": True,
                "attribution_text": f"{attribution or ''} ({lic}) {source_url or ''}".strip(),
                "share_alike": has_sa,
                "depicts_identifiable_person": depicts_identifiable_person,
            }

        # Unknown licenses fail closed
        return {
            "license_spdx": lic or "UNKNOWN",
            "commercial_allowed": False,
            "attribution_required": True,
            "attribution_text": attribution or source_url or "Unknown License",
            "share_alike": False,
            "depicts_identifiable_person": depicts_identifiable_person,
        }

    def record_job_rights(self, job_id: str, asset_rights_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Persist normalized rights records into SQLite for PolicyGate auditing."""
        rows: List[Dict[str, Any]] = []
        for item in asset_rights_items:
            norm = self.normalize_license(
                provider=item.get("provider", ""),
                raw_license=item.get("raw_license"),
                source_url=item.get("source_url"),
                attribution=item.get("attribution"),
                depicts_identifiable_person=bool(item.get("depicts_identifiable_person", False)),
            )
            asset_id = item.get("asset_id") or uuid.uuid4().hex[:10]
            rid = f"rig_{hashlib.sha256(f'{job_id}|{asset_id}'.encode()).hexdigest()[:12]}"
            rows.append({
                "rights_id": rid,
                "asset_id": asset_id,
                "source_url": item.get("source_url") or "local://generated",
                "provider": item.get("provider", "unknown"),
                **norm,
            })
        self.db.save_rights_records(job_id, rows)
        return rows

    def audit_job_rights(self, job_id: str) -> Dict[str, Any]:
        """Verify all job visual assets are commercially cleared with valid attributions."""
        records = self.db.get_rights_for_job(job_id)
        if not records:
            return {"cleared": False, "reasons": ["No rights_ledger records present for visual assets"], "attributions": []}

        reasons: List[str] = []
        attributions: List[str] = []
        for rec in records:
            if not rec["commercial_allowed"]:
                reasons.append(
                    f"Asset {rec['asset_id']} ({rec['provider']}, license={rec['license_spdx']}) is not commercially cleared"
                )
            if rec["share_alike"]:
                reasons.append(
                    f"Asset {rec['asset_id']} carries ShareAlike license ({rec['license_spdx']})"
                )
            if rec["attribution_required"]:
                if not rec.get("attribution_text"):
                    reasons.append(f"Asset {rec['asset_id']} requires attribution text but none is stored")
                else:
                    attributions.append(str(rec["attribution_text"]))

        return {
            "cleared": len(reasons) == 0,
            "reasons": reasons,
            "attributions": list(dict.fromkeys(attributions)),
            "record_count": len(records),
        }

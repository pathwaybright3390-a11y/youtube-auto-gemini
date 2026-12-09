from dataclasses import dataclass
from typing import List


@dataclass
class Evidence:
    claim: str
    source_url: str
    supporting_text: str


def check_evidence(claim: str, evidence: List[Evidence]) -> dict:
    valid = [
        item for item in evidence
        if item.source_url.strip() and item.supporting_text.strip()
    ]

    return {
        "claim": claim,
        "evidence_count": len(valid),
        "status": "needs_review" if valid else "no_evidence",
        "evidence": [
            {
                "source": item.source_url,
                "support": item.supporting_text
            }
            for item in valid
        ]
    }

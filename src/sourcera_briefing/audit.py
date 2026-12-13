"""Hand-audit worksheet generator for manually verifying 10 bullets against archive sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sourcera_briefing.archive import NewsArchive
from sourcera_briefing.data import save_json
from sourcera_briefing.schemas import BriefingOutput


def build_hand_audit_worksheet(
    briefings: list[BriefingOutput],
    archive: NewsArchive,
    output_dir: Path,
    max_bullets: int = 10,
) -> dict[str, Any]:
    """Extract up to 10 bullets from the first 4 required requests alongside exact source text.

    Writes both `hand_audit_worksheet.md` (easy to inspect by eye) and a structured
    JSON skeleton (`hand_audit_candidates.json`) ready for manual verification verdicts.
    """
    candidates: list[dict[str, Any]] = []
    # Focus strictly on the 4 required requests per the brief
    for req_idx, briefing in enumerate(briefings[:4], start=1):
        # Include verified bullets first
        for b_idx, bullet in enumerate(briefing.bullets, start=1):
            if len(candidates) >= max_bullets:
                break
            source_texts = {
                cid: (archive.get_article(cid).text if archive.get_article(cid) else "")
                for cid in bullet.cited_article_ids
            }
            candidates.append(
                {
                    "audit_id": len(candidates) + 1,
                    "request_index": req_idx,
                    "request": briefing.request,
                    "bullet_index": b_idx,
                    "disposition": "kept_verified",
                    "was_rewritten": bullet.was_rewritten,
                    "original_text": bullet.original_text,
                    "final_text": bullet.text,
                    "cited_article_ids": bullet.cited_article_ids,
                    "checker_verdict": bullet.claim_check.label,
                    "checker_confidence": bullet.claim_check.confidence,
                    "checker_evidence": bullet.claim_check.evidence_sentences,
                    "checker_rationale": bullet.claim_check.rationale,
                    "source_texts": source_texts,
                }
            )
        # Also record any dropped bullets so we can audit what the checker caught
        for d_idx, dropped in enumerate(briefing.dropped_bullets, start=1):
            if len(candidates) >= max_bullets:
                break
            source_texts = {
                cid: (archive.get_article(cid).text if archive.get_article(cid) else "")
                for cid in dropped.cited_article_ids
            }
            candidates.append(
                {
                    "audit_id": len(candidates) + 1,
                    "request_index": req_idx,
                    "request": briefing.request,
                    "bullet_index": f"dropped-{d_idx}",
                    "disposition": "dropped_by_checker",
                    "was_rewritten": dropped.rewritten_text is not None,
                    "original_text": dropped.original_text,
                    "final_text": dropped.rewritten_text or dropped.original_text,
                    "cited_article_ids": dropped.cited_article_ids,
                    "checker_verdict": dropped.claim_check.label,
                    "checker_confidence": dropped.claim_check.confidence,
                    "checker_evidence": dropped.claim_check.evidence_sentences,
                    "checker_rationale": dropped.claim_check.rationale,
                    "source_texts": source_texts,
                }
            )

    payload = {
        "n_candidates": len(candidates),
        "candidates": candidates,
    }
    save_json(output_dir / "hand_audit_candidates.json", payload)

    md_lines = [
        "# Hand-Audit Worksheet (10 Bullets from the 4 Required Requests)",
        "",
        "Each bullet is paired with its exact cited German source text from `gnad10`.",
        "",
    ]
    for item in candidates:
        md_lines.extend(
            [
                f"## Bullet {item['audit_id']} — Request #{item['request_index']} ({item['disposition']})",
                f"- **Request**: {item['request']}",
                f"- **Final bullet**: {item['final_text']}",
                f"- **Rewritten?**: {item['was_rewritten']}"
                + (
                    f" (Original: {item['original_text']})"
                    if item["was_rewritten"] and item["original_text"]
                    else ""
                ),
                f"- **Cited IDs**: {', '.join(item['cited_article_ids'])}",
                f"- **Checker**: `{item['checker_verdict']}` (conf={item['checker_confidence']}) — {item['checker_rationale']}",
                "- **Cited source text(s)**:",
            ]
        )
        for cid, txt in item["source_texts"].items():
            md_lines.append(f"  - **{cid}**: {txt}")
        md_lines.append("")

    worksheet_path = output_dir / "hand_audit_worksheet.md"
    worksheet_path.parent.mkdir(parents=True, exist_ok=True)
    worksheet_path.write_text("\n".join(md_lines), encoding="utf-8")
    return payload

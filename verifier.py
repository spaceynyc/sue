from __future__ import annotations

from typing import Any, Dict

from differ import diff_images


def _matches_expected(expected: str, diff_result: Dict[str, Any]) -> bool:
    expected_lower = (expected or "").strip().lower()
    if not expected_lower:
        return bool(diff_result["regions_changed"] or diff_result["text_changes"])
    if expected_lower in (diff_result.get("summary") or "").lower():
        return True
    for c in diff_result.get("text_changes", []):
        if expected_lower in (c.get("to") or "").lower() or expected_lower in (c.get("from") or "").lower():
            return True
    return False


def verify_action(action: str, expected_outcome: str, before_path: str, after_path: str, before_map: Dict[str, Any] | None = None, after_map: Dict[str, Any] | None = None) -> Dict[str, Any]:
    diff_result = diff_images(before_path, after_path, before_map=before_map, after_map=after_map)
    verified = _matches_expected(expected_outcome, diff_result)
    significant = bool(diff_result.get("regions_changed") or diff_result.get("text_changes"))
    return {
        "action": action,
        "expected_outcome": expected_outcome,
        "verified": verified,
        "actual_changes": diff_result,
        "retry_suggested": (not verified and not significant),
    }

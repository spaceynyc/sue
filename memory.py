from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
from skimage.metrics import structural_similarity as ssim

from detector import full_scan

TEMPLATE_DIR = Path(__file__).parent / "templates"
TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)


def _template_path(name: str) -> Path:
    safe = "".join(c for c in name if c.isalnum() or c in ("_", "-", ".")).strip(".")
    if not safe:
        raise ValueError("Invalid template name")
    return TEMPLATE_DIR / f"{safe}.json"


def remember_screen(name: str, image_path: str) -> Dict[str, Any]:
    analysis = full_scan(image_path)
    template = {
        "name": name,
        "image_path": image_path,
        "screen_map": analysis["screen_map"],
        "pixel_ratio_used": analysis.get("pixel_ratio_used", 1.0),
    }
    p = _template_path(name)
    p.write_text(json.dumps(template, indent=2))
    return {
        "saved": True,
        "template": name,
        "path": str(p),
        "region_count": len(template["screen_map"].get("regions", [])),
    }


def _load_templates() -> List[Dict[str, Any]]:
    templates: List[Dict[str, Any]] = []
    for p in TEMPLATE_DIR.glob("*.json"):
        try:
            templates.append(json.loads(p.read_text()))
        except Exception:
            continue
    return templates


def _image_similarity(path_a: str, path_b: str) -> float:
    a = cv2.imread(path_a)
    b = cv2.imread(path_b)
    if a is None or b is None:
        return 0.0
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    return float(ssim(gray_a, gray_b))


def _extract_tokens(screen_map: Dict[str, Any]) -> set[str]:
    toks: set[str] = set()
    for region in screen_map.get("regions", []):
        for e in region.get("elements", []):
            label = (e.get("label") or "").strip().lower()
            if label:
                toks.add(label)
    return toks


def recognize_screen(image_path: str) -> Dict[str, Any]:
    templates = _load_templates()
    if not templates:
        return {"match": None, "score": 0.0, "screen_map": {}, "known_templates": []}

    current = full_scan(image_path)
    current_map = current["screen_map"]
    current_tokens = _extract_tokens(current_map)

    best = None
    best_score = -1.0
    for t in templates:
        img_score = _image_similarity(t.get("image_path", ""), image_path)
        tmpl_map = t.get("screen_map", {})
        tmpl_tokens = _extract_tokens(tmpl_map)
        union = max(len(current_tokens | tmpl_tokens), 1)
        text_score = len(current_tokens & tmpl_tokens) / union
        score = 0.65 * img_score + 0.35 * text_score
        if score > best_score:
            best_score = score
            best = t

    return {
        "match": best.get("name") if best else None,
        "score": round(float(best_score), 4) if best else 0.0,
        "screen_map": current_map,
        "known_templates": [t.get("name") for t in templates],
    }

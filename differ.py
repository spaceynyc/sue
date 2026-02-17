from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytesseract
from skimage.metrics import structural_similarity as ssim


def _extract_lines(img_bgr: np.ndarray) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
    lines: List[Tuple[str, Tuple[int, int, int, int]]] = []
    for i in range(len(data["text"])):
        txt = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if not txt or conf < 35:
            continue
        lines.append((txt, (int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i]))))
    return lines


def _text_changes(before_lines: List[Tuple[str, tuple]], after_lines: List[Tuple[str, tuple]]) -> List[Dict[str, Any]]:
    before_texts = [t for t, _ in before_lines]
    after_texts = [t for t, _ in after_lines]
    sm = SequenceMatcher(None, before_texts, after_texts)
    out: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        before_chunk = " ".join(before_texts[i1:i2]).strip()
        after_chunk = " ".join(after_texts[j1:j2]).strip()
        if not before_chunk and not after_chunk:
            continue
        box = after_lines[j1][1] if j1 < len(after_lines) else before_lines[i1][1]
        out.append(
            {
                "from": before_chunk,
                "to": after_chunk,
                "location": {"x": int(box[0]), "y": int(box[1]), "width": int(box[2]), "height": int(box[3])},
            }
        )
    return out


def _regions_from_ssim(before_gray: np.ndarray, after_gray: np.ndarray) -> Tuple[float, List[Dict[str, int]]]:
    score, diff = ssim(before_gray, after_gray, full=True)
    diff_u8 = ((1.0 - diff) * 255).astype(np.uint8)
    thresh = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: List[Dict[str, int]] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 160:
            continue
        regions.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h)})
    regions.sort(key=lambda r: (r["y"], r["x"]))
    return float(score), regions


def region_changes_from_maps(before_map: Dict[str, Any], after_map: Dict[str, Any]) -> List[Dict[str, Any]]:
    before_regions = before_map.get("regions", []) if before_map else []
    after_regions = after_map.get("regions", []) if after_map else []
    out: List[Dict[str, Any]] = []
    max_len = max(len(before_regions), len(after_regions))
    for idx in range(max_len):
        b = before_regions[idx] if idx < len(before_regions) else None
        a = after_regions[idx] if idx < len(after_regions) else None
        out.append(
            {
                "index": idx,
                "before_type": b.get("type") if b else None,
                "after_type": a.get("type") if a else None,
                "changed": b != a,
                "before_bounds": b.get("bounds") if b else None,
                "after_bounds": a.get("bounds") if a else None,
            }
        )
    return out


def diff_images(before_path: str, after_path: str, before_map: Dict[str, Any] | None = None, after_map: Dict[str, Any] | None = None) -> Dict[str, Any]:
    before = cv2.imread(before_path)
    after = cv2.imread(after_path)
    if before is None:
        raise FileNotFoundError(f"Could not read before image: {before_path}")
    if after is None:
        raise FileNotFoundError(f"Could not read after image: {after_path}")
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))

    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

    score, changed_regions = _regions_from_ssim(before_gray, after_gray)
    text_changes = _text_changes(_extract_lines(before), _extract_lines(after))

    summary = "no significant visual change"
    if changed_regions or text_changes:
        summary = "screen state changed"
        if len(changed_regions) <= 2 and len(text_changes) <= 1:
            summary = "small UI update"
        elif len(changed_regions) > 8:
            summary = "major layout change"

    return {
        "ssim": round(score, 6),
        "regions_changed": changed_regions,
        "text_changes": text_changes,
        "region_changes": region_changes_from_maps(before_map or {}, after_map or {}),
        "summary": summary,
    }

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pytesseract

from grouper import group_elements
from preprocessor import build_pipelines, detect_quality_need, edge_sharpness, resize_logical, to_gray


def _normalize_text(text: str) -> str:
    # Light cleanup only — do NOT swap o/O/0 here; that destroys real text.
    # OCR confusion matching is handled at search time (sue.sh find).
    return text.strip()


def _roi_candidates(gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
    edges = cv2.Canny(gray, 70, 170)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = gray.shape[:2]
    rois: List[Tuple[int, int, int, int]] = []
    for c in contours:
        x, y, rw, rh = cv2.boundingRect(c)
        area = rw * rh
        if area < 180 or area > int(w * h * 0.65):
            continue
        pad = 3
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + rw + pad)
        y1 = min(h, y + rh + pad)
        rois.append((x0, y0, x1 - x0, y1 - y0))

    # Ensure some broad coverage in case contours miss text blocks.
    if not rois:
        rois = [(0, 0, w, h)]
    return rois


def _ocr_roi(gray: np.ndarray, roi: Tuple[int, int, int, int], aggressive: bool) -> List[Dict[str, Any]]:
    x, y, w, h = roi
    crop = gray[y : y + h, x : x + w]
    pipelines = build_pipelines(crop, aggressive=aggressive)

    best_elems: List[Dict[str, Any]] = []
    best_score = -1.0
    for p in pipelines:
        data = pytesseract.image_to_data(p.image, output_type=pytesseract.Output.DICT, config="--psm 6")
        elems: List[Dict[str, Any]] = []
        confs: List[float] = []
        for i in range(len(data["text"])):
            txt = _normalize_text((data["text"][i] or "").strip())
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1.0
            if not txt or conf < 20:
                continue
            lx = int(data["left"][i]) + x
            ly = int(data["top"][i]) + y
            lw = int(data["width"][i])
            lh = int(data["height"][i])
            elems.append(
                {
                    "label": txt,
                    "type": "text",
                    "x": lx,
                    "y": ly,
                    "width": lw,
                    "height": lh,
                    "confidence": round(conf / 100.0, 3),
                    "ocr_conf_raw": conf,
                }
            )
            confs.append(conf)

        score = float(mean(confs)) if confs else 0.0
        if score > best_score:
            best_score = score
            best_elems = elems

    return best_elems


def _merge_line_fragments(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not elements:
        return elements
    elems = sorted(elements, key=lambda e: (e["y"], e["x"]))
    merged: List[Dict[str, Any]] = []

    for e in elems:
        if not merged:
            merged.append(e)
            continue
        prev = merged[-1]
        same_line = abs(prev["y"] - e["y"]) <= 5
        gap = e["x"] - (prev["x"] + prev["width"])
        close = gap <= max(16, int(min(prev["height"], e["height"]) * 1.8))
        if same_line and close:
            prev["label"] = _normalize_text(f"{prev['label']}{'' if gap <= 1 else ' '}{e['label']}").replace(" - ", "-")
            right = max(prev["x"] + prev["width"], e["x"] + e["width"])
            prev["width"] = right - prev["x"]
            prev["height"] = max(prev["height"], e["height"])
            prev["confidence"] = round(max(prev["confidence"], e["confidence"]), 3)
            prev["ocr_conf_raw"] = max(prev.get("ocr_conf_raw", 0.0), e.get("ocr_conf_raw", 0.0))
        else:
            merged.append(e)

    return merged


def _dedupe(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for e in elements:
        replaced = False
        for i, ex in enumerate(out):
            if abs(ex["x"] - e["x"]) < 4 and abs(ex["y"] - e["y"]) < 4 and abs(ex["width"] - e["width"]) < 8:
                if e["confidence"] > ex["confidence"]:
                    out[i] = e
                replaced = True
                break
        if not replaced:
            out.append(e)
    return out


def _region_confidence(region: Dict[str, Any], gray: np.ndarray) -> float:
    elems = region["elements"]
    if not elems:
        return 0.0
    avg_ocr = float(mean([e.get("ocr_conf_raw", e.get("confidence", 0) * 100) for e in elems])) / 100.0
    b = region["bounds"]
    crop = gray[b["y"] : b["y"] + b["height"], b["x"] : b["x"] + b["width"]]
    if crop.size == 0:
        return round(avg_ocr, 3)
    density = min(1.0, len(elems) / max((b["width"] * b["height"]) / 15000.0, 1.0))
    sharp = min(1.0, edge_sharpness(crop) / 350.0)
    return round(0.6 * avg_ocr + 0.25 * density + 0.15 * sharp, 3)


def full_scan(image_path: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    logical_bgr, ratio = resize_logical(image_bgr)
    gray = to_gray(logical_bgr)

    # Strategy: Run TWO whole-image OCR passes in parallel (fast).
    # ROI-based OCR is slower due to per-call Tesseract overhead.
    # Pass 1: enhanced grayscale (contrast boost)
    # Pass 2: raw grayscale (catches what enhancement distorts)
    from PIL import Image, ImageEnhance

    enhanced = cv2.convertScaleAbs(gray, alpha=2.5, beta=8)

    def ocr_pass(img_gray, min_conf=15):
        data = pytesseract.image_to_data(img_gray, output_type=pytesseract.Output.DICT, config="--psm 6")
        elems = []
        for i in range(len(data["text"])):
            txt = _normalize_text((data["text"][i] or ""))
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = -1.0
            if not txt or conf < min_conf:
                continue
            elems.append({
                "label": txt,
                "type": "text",
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "width": int(data["width"][i]),
                "height": int(data["height"][i]),
                "confidence": round(conf / 100.0, 3),
                "ocr_conf_raw": conf,
            })
        return elems

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_enhanced = pool.submit(ocr_pass, enhanced, 15)
        f_raw = pool.submit(ocr_pass, gray, 15)
        elements_enh = f_enhanced.result()
        elements_raw = f_raw.result()

    # Merge: enhanced is primary, raw fills gaps (prefer longer labels at same position)
    elements = list(elements_enh)
    for e in elements_raw:
        dominated = False
        for ex in elements:
            if abs(ex["x"] - e["x"]) < 15 and abs(ex["y"] - e["y"]) < 15:
                if len(e["label"]) > len(ex["label"]):
                    ex["label"] = e["label"]
                    ex["confidence"] = e["confidence"]
                    ex["ocr_conf_raw"] = e["ocr_conf_raw"]
                dominated = True
                break
        if not dominated:
            elements.append(e)

    elements = _dedupe(elements)
    h, w = gray.shape[:2]
    regions = group_elements(elements, w, h)

    low_confidence_regions: List[int] = []
    for i, region in enumerate(regions):
        c = _region_confidence(region, gray)
        region["confidence"] = c
        if c < 0.55:
            low_confidence_regions.append(i)

    overall = float(mean([r["confidence"] for r in regions])) if regions else 0.0
    elapsed = (time.perf_counter() - t0) * 1000.0

    screen_map = {
        "regions": regions,
        "overall_confidence": round(overall, 3),
        "low_confidence_regions": low_confidence_regions,
        "element_count": len(regions),
        "scan_time_ms": round(elapsed, 2),
    }

    return {
        "image_path": image_path,
        "pixel_ratio_used": ratio,
        "logical_gray": gray,
        "screen_map": screen_map,
    }

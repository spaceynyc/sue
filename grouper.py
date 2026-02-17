from __future__ import annotations

from typing import Dict, Any, List, Tuple


def _bounds_of(elements: List[Dict[str, Any]]) -> Dict[str, int]:
    if not elements:
        return {"x": 0, "y": 0, "width": 0, "height": 0}
    min_x = min(e["x"] for e in elements)
    min_y = min(e["y"] for e in elements)
    max_x = max(e["x"] + e["width"] for e in elements)
    max_y = max(e["y"] + e["height"] for e in elements)
    return {"x": min_x, "y": min_y, "width": max_x - min_x, "height": max_y - min_y}


def _estimate_grid(elements: List[Dict[str, Any]]) -> bool:
    if len(elements) < 6:
        return False
    ys = sorted(e["y"] for e in elements)
    row_gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    if not row_gaps:
        return False
    stable_rows = sum(1 for g in row_gaps if 10 <= g <= 60)
    return stable_rows >= max(3, int(len(row_gaps) * 0.4))


def group_elements(elements: List[Dict[str, Any]], width: int, height: int) -> List[Dict[str, Any]]:
    top_band = int(height * 0.15)
    left_band = int(width * 0.2)
    right_band = int(width * 0.8)

    toolbar = [e for e in elements if e["y"] <= top_band]
    left_sidebar = [e for e in elements if e["x"] <= left_band and e["y"] > top_band]
    right_sidebar = [e for e in elements if e["x"] >= right_band and e["y"] > top_band]

    assigned_ids = {id(e) for e in toolbar + left_sidebar + right_sidebar}
    content = [e for e in elements if id(e) not in assigned_ids]

    modal_candidates = []
    for e in content:
        area = e["width"] * e["height"]
        if e.get("type") == "container" and area >= int(width * height * 0.06):
            cx = e["x"] + e["width"] / 2
            cy = e["y"] + e["height"] / 2
            if width * 0.2 <= cx <= width * 0.8 and height * 0.2 <= cy <= height * 0.85:
                modal_candidates.append(e)

    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    if toolbar:
        groups.append(("toolbar", toolbar))
    if left_sidebar:
        groups.append(("sidebar", left_sidebar))
    if right_sidebar:
        groups.append(("sidebar", right_sidebar))

    if modal_candidates:
        modal_ids = {id(e) for e in modal_candidates}
        modal_contents = [e for e in content if id(e) in modal_ids]
        groups.append(("dialog", modal_contents))
        content = [e for e in content if id(e) not in modal_ids]

    if _estimate_grid(content):
        groups.append(("grid", content))
    elif content:
        groups.append(("content", content))

    regions: List[Dict[str, Any]] = []
    for region_type, items in groups:
        regions.append(
            {
                "type": region_type,
                "bounds": _bounds_of(items),
                "elements": sorted(items, key=lambda e: (e["y"], e["x"])),
            }
        )

    return regions

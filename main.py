from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from skimage.metrics import structural_similarity as ssim

from detector import full_scan
from differ import diff_images
from memory import recognize_screen, remember_screen
from state import STORE
from verifier import verify_action


app = FastAPI(title="Screen Understanding Engine", version="2.0.0")


class AnalyzeRequest(BaseModel):
    image_path: Optional[str] = None
    force_full: bool = False


class DiffRequest(BaseModel):
    before_path: str
    after_path: str


class VerifyRequest(BaseModel):
    action: str
    expected_outcome: Optional[str] = None
    expected: Optional[str] = None
    before_path: str
    after_path: str


class RememberRequest(BaseModel):
    name: str
    image_path: str


class RecognizeRequest(BaseModel):
    image_path: str


class ExecuteRequest(BaseModel):
    plan: list = Field(default_factory=list)
    verify_each: bool = False
    stop_on_fail: bool = True


def _take_screenshot() -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    subprocess.run(["/usr/sbin/screencapture", "-x", "-D1", tmp.name], check=True)
    return tmp.name


def _changed_enough(prev_gray, new_gray, threshold: float = 0.02) -> bool:
    """Compare two grayscale images. Returns True if they differ significantly.
    Uses normalized pixel difference instead of SSIM (scikit-image SSIM is buggy
    on large images in v0.25.2)."""
    if prev_gray is None:
        return True
    if prev_gray.shape != new_gray.shape:
        return True
    import numpy as np
    diff = np.mean(np.abs(prev_gray.astype(np.float32) - new_gray.astype(np.float32))) / 255.0
    return diff > threshold  # >2% pixel change = different screen


def _merge_delta(previous_map: dict, new_map: dict) -> dict:
    prev_regions = previous_map.get("regions", [])
    new_regions = new_map.get("regions", [])
    out_regions = []
    max_len = max(len(prev_regions), len(new_regions))
    for i in range(max_len):
        p = prev_regions[i] if i < len(prev_regions) else None
        n = new_regions[i] if i < len(new_regions) else None
        use = n if n is not None else p
        changed = p != n
        region = dict(use)
        region["changed"] = changed
        out_regions.append(region)

    merged = dict(new_map)
    merged["regions"] = out_regions
    return merged


@app.get("/health")
def health():
    snap = STORE.snapshot()
    return {
        "ok": True,
        "service": "screen-understanding-engine",
        "version": "2.0.0",
        "timing": snap.get("stats", {}),
    }


@app.get("/state")
def get_state():
    return STORE.snapshot()


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    try:
        image_path = req.image_path or _take_screenshot()
        if not Path(image_path).exists():
            raise FileNotFoundError(image_path)

        t0 = time.perf_counter()

        # Delta check FIRST — compare grayscale before running expensive OCR
        import cv2
        from preprocessor import resize_logical, to_gray
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(image_path)
        logical_bgr, ratio = resize_logical(image_bgr)
        gray = to_gray(logical_bgr)

        prev = STORE.get()
        if not req.force_full and prev.screen_map is not None and prev.image_gray is not None:
            if not _changed_enough(prev.image_gray, gray):
                merged = dict(prev.screen_map)
                merged["scan_time_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                merged["regions"] = [dict(r, changed=False) for r in merged.get("regions", [])]
                STORE.update(
                    image_path=image_path,
                    image_gray=gray,
                    image_shape=gray.shape,
                    screen_map=merged,
                    mode="delta",
                    elapsed_ms=merged["scan_time_ms"],
                )
                return {"delta": True, "screen_map": merged}

        # Screen changed or force_full — run full OCR
        analysis = full_scan(image_path)
        gray = analysis["logical_gray"]
        screen_map = analysis["screen_map"]
        delta = False

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        screen_map["scan_time_ms"] = elapsed_ms
        STORE.update(
            image_path=image_path,
            image_gray=gray,
            image_shape=gray.shape,
            screen_map=screen_map,
            mode="delta" if delta else "full",
            elapsed_ms=elapsed_ms,
        )
        return {"delta": delta, "screen_map": screen_map}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/diff")
def diff(req: DiffRequest):
    try:
        before_map = full_scan(req.before_path)["screen_map"]
        after_map = full_scan(req.after_path)["screen_map"]
        result = diff_images(req.before_path, req.after_path, before_map=before_map, after_map=after_map)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/verify")
def verify(req: VerifyRequest):
    try:
        expected = req.expected_outcome or req.expected or ""
        return verify_action(req.action, expected, req.before_path, req.after_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/remember")
def remember(req: RememberRequest):
    try:
        return remember_screen(req.name, req.image_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recognize")
def recognize(req: RecognizeRequest):
    try:
        return recognize_screen(req.image_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/execute")
def execute(req: ExecuteRequest):
    try:
        from executor import PlanExecutor

        executor = PlanExecutor()
        return executor.run(req.plan, verify_each=req.verify_each, stop_on_fail=req.stop_on_fail)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


class WindowAnalyzeRequest(BaseModel):
    app: str
    force_full: bool = True


@app.post("/analyze/window")
def analyze_window(req: WindowAnalyzeRequest):
    """Analyze a specific app's window, even if it's behind other windows."""
    try:
        from executor import PlanExecutor

        executor = PlanExecutor()
        path = executor._take_screenshot(app_name=req.app)
        analysis = full_scan(path)
        return {"app": req.app, "screen_map": analysis["screen_map"]}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=7890, reload=False)

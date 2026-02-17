from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessResult:
    name: str
    image: np.ndarray


def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    if len(image_bgr.shape) == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)


def edge_sharpness(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.var(lap))


def detect_quality_need(confidences: List[float], gray: np.ndarray) -> bool:
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    sharpness = edge_sharpness(gray)
    return avg_conf < 50.0 or sharpness < 50.0


def _pipeline_standard(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.convertScaleAbs(blur, alpha=1.8, beta=6)


def _pipeline_high_contrast(gray: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(gray, alpha=2.5, beta=8)


def _pipeline_aggressive(gray: np.ndarray) -> np.ndarray:
    enhanced = cv2.convertScaleAbs(gray, alpha=3.0, beta=12)
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(enhanced, -1, sharpen_kernel)
    return cv2.adaptiveThreshold(
        sharp,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        7,
    )


def build_pipelines(gray: np.ndarray, aggressive: bool = False) -> List[PreprocessResult]:
    outputs = [
        PreprocessResult("raw", gray),
        PreprocessResult("standard", _pipeline_standard(gray)),
        PreprocessResult("high_contrast", _pipeline_high_contrast(gray)),
    ]
    if aggressive:
        outputs.append(PreprocessResult("aggressive", _pipeline_aggressive(gray)))
    return outputs


def resize_logical(image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    ratio = 2.0 if max(w, h) > 3000 else 1.0
    if ratio == 1.0:
        return image_bgr, ratio
    resized = cv2.resize(image_bgr, (int(w / ratio), int(h / ratio)), interpolation=cv2.INTER_AREA)
    return resized, ratio

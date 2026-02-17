from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, Optional


@dataclass
class EngineStats:
    last_full_scan_ms: float = 0.0
    last_delta_scan_ms: float = 0.0
    last_mode: str = "none"


@dataclass
class ScreenState:
    image_path: Optional[str] = None
    image_gray: Any = None
    image_shape: Optional[tuple] = None
    screen_map: Optional[Dict[str, Any]] = None
    stats: EngineStats = field(default_factory=EngineStats)


class StateStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._state = ScreenState()

    def get(self) -> ScreenState:
        with self._lock:
            return self._state

    def update(self, *, image_path: str, image_gray: Any, image_shape: tuple, screen_map: Dict[str, Any], mode: str, elapsed_ms: float) -> None:
        with self._lock:
            self._state.image_path = image_path
            self._state.image_gray = image_gray
            self._state.image_shape = image_shape
            self._state.screen_map = screen_map
            self._state.stats.last_mode = mode
            if mode == "full":
                self._state.stats.last_full_scan_ms = elapsed_ms
            else:
                self._state.stats.last_delta_scan_ms = elapsed_ms

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "has_state": self._state.screen_map is not None,
                "image_path": self._state.image_path,
                "image_shape": self._state.image_shape,
                "screen_map": self._state.screen_map,
                "stats": {
                    "last_mode": self._state.stats.last_mode,
                    "last_full_scan_ms": round(self._state.stats.last_full_scan_ms, 2),
                    "last_delta_scan_ms": round(self._state.stats.last_delta_scan_ms, 2),
                },
            }


STORE = StateStore()

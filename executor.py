from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import Quartz

from detector import full_scan


CONFUSIONS = {
    "l": "1",
    "1": "l",
    "0": "O",
    "O": "0",
    "o": "0",
    "I": "l",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8",
}

ACTION_UI_SETTLE_MS = 200


KEY_CODES = {
    "enter": 36,
    "return": 36,
    "escape": 53,
    "esc": 53,
    "tab": 48,
    "space": 49,
    "delete": 51,
    "cmd": 55,
    "win": 55,
    "super": 55,
    "alt": 58,
    "ctrl": 59,
    "shift": 56,
    "up": 126,
    "down": 125,
    "left": 123,
    "right": 124,
    "home": 115,
    "end": 119,
    "pageup": 116,
    "pagedown": 121,
    "f1": 122,
    "f2": 120,
    "f3": 99,
    "f4": 118,
    "f5": 96,
    "a": 0,
    "b": 11,
    "c": 8,
    "d": 2,
    "e": 14,
    "f": 3,
    "g": 5,
    "h": 4,
    "i": 34,
    "j": 38,
    "k": 40,
    "l": 37,
    "m": 46,
    "n": 45,
    "o": 31,
    "p": 35,
    "q": 12,
    "r": 15,
    "s": 1,
    "t": 17,
    "u": 32,
    "v": 9,
    "w": 13,
    "x": 7,
    "y": 16,
    "z": 6,
    "0": 29,
    "1": 18,
    "2": 19,
    "3": 20,
    "4": 21,
    "5": 23,
    "6": 22,
    "7": 26,
    "8": 28,
    "9": 25,
}

MOD_FLAGS = {
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "control": Quartz.kCGEventFlagMaskControl,
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "command": Quartz.kCGEventFlagMaskCommand,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "option": Quartz.kCGEventFlagMaskAlternate,
    "shift": Quartz.kCGEventFlagMaskShift,
}


class PlanExecutor:
    def __init__(self) -> None:
        pass

    def run(self, plan: List[Dict[str, Any]], verify_each: bool = False, stop_on_fail: bool = True) -> Dict[str, Any]:
        start = time.perf_counter()
        log: List[Dict[str, Any]] = []
        steps_completed = 0

        prev_gray: Optional[np.ndarray] = None

        for i, step in enumerate(plan or []):
            step_t0 = time.perf_counter()
            action = str(step.get("action", "")).lower().strip()
            entry: Dict[str, Any] = {"step": i, "action": action}

            try:
                if action == "click":
                    target = step.get("target")
                    if not target:
                        raise ValueError("click action requires 'target'")

                    screenshot_path = self._take_screenshot()
                    analysis = full_scan(screenshot_path)
                    prev_gray = analysis["logical_gray"]
                    element, score = self._find_best_element(analysis["screen_map"], str(target))
                    source = "ocr"

                    if element is None:
                        # Vision fallback — ask GPT-4o to find it
                        vision_result = self._find_by_vision(screenshot_path, str(target))
                        if vision_result is None:
                            raise ValueError(f"Target '{target}' not found on screen (OCR + vision both failed)")
                        x = vision_result["x"] + int(float(step.get("offset_y", 0)))  # offset_y still applies
                        y = vision_result["y"] + int(float(step.get("offset_y", 0)))
                        # Actually offset_y should only apply to y
                        x = vision_result["x"]
                        y = vision_result["y"] + int(float(step.get("offset_y", 0)))
                        score = 0.5  # synthetic confidence for vision
                        source = "vision"
                        found_label = vision_result.get("label", target)
                    else:
                        x = int(round(element["x"] + element["width"] / 2.0))
                        y = int(round(element["y"] + element["height"] / 2.0 + float(step.get("offset_y", 0))))
                        found_label = element.get("label")

                    click_type = str(step.get("click_type", "single")).lower()

                    if click_type == "double":
                        self._double_click(x, y)
                    else:
                        self._click(x, y)
                    self._sleep_ms(ACTION_UI_SETTLE_MS)

                    entry.update(
                        {
                            "target": target,
                            "click_type": click_type,
                            "found_label": found_label,
                            "found_at": {"x": x, "y": y},
                            "confidence": round(score, 3),
                            "source": source,
                        }
                    )

                    if verify_each:
                        verify_info, prev_gray = self._verify_delta(prev_gray)
                        entry["verify"] = verify_info

                elif action == "click_xy":
                    x = int(step.get("x"))
                    y = int(step.get("y"))
                    self._click(x, y)
                    self._sleep_ms(ACTION_UI_SETTLE_MS)
                    entry.update({"x": x, "y": y})

                    if verify_each:
                        verify_info, prev_gray = self._verify_delta(prev_gray)
                        entry["verify"] = verify_info

                elif action == "type":
                    text = str(step.get("text", ""))
                    self._type_text(text)
                    self._sleep_ms(ACTION_UI_SETTLE_MS)
                    entry["text"] = text

                    if verify_each:
                        if prev_gray is None:
                            before = self._scan_now()
                            prev_gray = before["logical_gray"]
                        verify_info, prev_gray = self._verify_delta(prev_gray)
                        entry["verify"] = verify_info

                elif action == "key":
                    key = step.get("key")
                    if not key:
                        raise ValueError("key action requires 'key'")
                    self._press_key_combo(str(key))
                    self._sleep_ms(ACTION_UI_SETTLE_MS)
                    entry["key"] = key

                    if verify_each:
                        if prev_gray is None:
                            before = self._scan_now()
                            prev_gray = before["logical_gray"]
                        verify_info, prev_gray = self._verify_delta(prev_gray)
                        entry["verify"] = verify_info

                elif action == "scroll":
                    amount = int(step.get("amount", step.get("delta", -120)))
                    self._scroll(amount)
                    self._sleep_ms(ACTION_UI_SETTLE_MS)
                    entry["amount"] = amount

                    if verify_each:
                        if prev_gray is None:
                            before = self._scan_now()
                            prev_gray = before["logical_gray"]
                        verify_info, prev_gray = self._verify_delta(prev_gray)
                        entry["verify"] = verify_info

                elif action == "wait":
                    ms = int(step.get("ms", 0))
                    self._sleep_ms(ms)
                    entry["ms"] = ms

                elif action == "verify":
                    expect = step.get("expect")
                    if not expect:
                        raise ValueError("verify action requires 'expect'")
                    screenshot_path = self._take_screenshot()
                    analysis = full_scan(screenshot_path)
                    prev_gray = analysis["logical_gray"]
                    element, score = self._find_best_element(analysis["screen_map"], str(expect))
                    source = "ocr"

                    if element is None:
                        # Vision fallback for verify too
                        vision_result = self._find_by_vision(screenshot_path, str(expect))
                        if vision_result is None:
                            raise ValueError(f"Expected text '{expect}' not found (OCR + vision both failed)")
                        entry.update(
                            {
                                "expect": expect,
                                "found_label": vision_result.get("label", expect),
                                "found_at": {"x": vision_result["x"], "y": vision_result["y"]},
                                "confidence": 0.5,
                                "source": "vision",
                            }
                        )
                    else:
                        entry.update(
                            {
                                "expect": expect,
                                "found_label": element.get("label"),
                                "found_at": {
                                    "x": int(round(element["x"] + element["width"] / 2.0)),
                                    "y": int(round(element["y"] + element["height"] / 2.0)),
                                },
                                "confidence": round(score, 3),
                                "source": "ocr",
                            }
                        )

                elif action == "focus":
                    app_name = step.get("app")
                    if not app_name:
                        raise ValueError("focus action requires 'app'")
                    result = subprocess.run(
                        ["osascript", "-e", f'tell application "{app_name}" to activate'],
                        capture_output=True, text=True, timeout=5,
                    )
                    if result.returncode != 0:
                        raise ValueError(f"Failed to focus '{app_name}': {result.stderr.strip()}")
                    self._sleep_ms(500)  # give window time to come forward
                    entry["app"] = app_name

                else:
                    raise ValueError(f"Unsupported action '{action}'")

                entry["status"] = "ok"
                steps_completed += 1

            except Exception as e:
                entry["status"] = "error"
                entry["error"] = str(e)
                entry["time_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 2)
                log.append(entry)

                if stop_on_fail:
                    return {
                        "success": False,
                        "steps_completed": steps_completed,
                        "steps_total": len(plan or []),
                        "failed_step": i,
                        "error": str(e),
                        "execution_time_ms": round((time.perf_counter() - start) * 1000.0, 2),
                        "log": log,
                    }
                continue

            entry["time_ms"] = round((time.perf_counter() - step_t0) * 1000.0, 2)
            log.append(entry)

        return {
            "success": steps_completed == len(plan or []),
            "steps_completed": steps_completed,
            "steps_total": len(plan or []),
            "execution_time_ms": round((time.perf_counter() - start) * 1000.0, 2),
            "log": log,
        }

    def _scan_now(self) -> Dict[str, Any]:
        path = self._take_screenshot()
        return full_scan(path)

    def _take_screenshot(self, app_name: Optional[str] = None) -> str:
        """Capture screen. If app_name given, capture that app's window (even if behind others)."""
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        if app_name:
            wid = self._get_window_id(app_name)
            if wid:
                subprocess.run(["/usr/sbin/screencapture", "-x", "-l", str(wid), tmp.name], check=True)
                return tmp.name
        # Default: main display
        subprocess.run(["/usr/sbin/screencapture", "-x", "-D1", tmp.name], check=True)
        return tmp.name

    @staticmethod
    def _get_window_id(app_name: str) -> Optional[int]:
        """Get the main window ID for an app by name using CGWindowListCopyWindowInfo."""
        try:
            window_list = Quartz.CGWindowListCopyWindowInfo(
                Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
                Quartz.kCGNullWindowID,
            )
            app_lower = app_name.lower()
            best = None
            best_area = 0
            for w in window_list:
                owner = (w.get("kCGWindowOwnerName", "") or "").lower()
                if app_lower in owner:
                    bounds = w.get("kCGWindowBounds", {})
                    area = bounds.get("Width", 0) * bounds.get("Height", 0)
                    if area > best_area:
                        best_area = area
                        best = w.get("kCGWindowNumber")
            return best
        except Exception:
            return None

    def _find_best_element(self, screen_map: Dict[str, Any], target: str) -> Tuple[Optional[Dict[str, Any]], float]:
        t = target.strip()
        if not t:
            return None, 0.0

        variants = self._text_variants(t)
        regions = screen_map.get("regions", [])

        candidates: List[Tuple[float, Dict[str, Any]]] = []
        for region in regions:
            for e in region.get("elements", []):
                label = str(e.get("label", ""))
                if not label:
                    continue
                label_l = label.lower()

                matched = False
                exact = False
                for v in variants:
                    vl = v.lower()
                    if vl and vl in label_l:
                        matched = True
                        exact = label_l == vl
                        break
                if not matched:
                    continue

                type_bonus = 0.25 if e.get("type") in {"button", "text"} else (-0.1 if e.get("type") == "container" else 0.0)
                conf = float(e.get("confidence", 0.0))
                exact_bonus = 0.25 if exact else 0.0
                len_bonus = min(0.15, len(t) / max(len(label), 1) * 0.15)
                score = conf + type_bonus + exact_bonus + len_bonus
                candidates.append((score, e))

        if not candidates:
            return None, 0.0

        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score, best = candidates[0]
        return best, best_score

    def _text_variants(self, text: str) -> List[str]:
        variants = {text}
        chars = list(text)
        for i, c in enumerate(chars):
            if c in CONFUSIONS:
                swapped = chars.copy()
                swapped[i] = CONFUSIONS[c]
                variants.add("".join(swapped))
            lc = c.lower()
            if lc in CONFUSIONS:
                swapped = chars.copy()
                repl = CONFUSIONS[lc]
                swapped[i] = repl if c.islower() else repl.upper()
                variants.add("".join(swapped))
        return list(variants)

    def _find_by_vision(self, screenshot_path: str, target: str) -> Optional[Dict[str, Any]]:
        """Use GPT-4o vision to locate a UI element when OCR fails.
        Returns {"x": int, "y": int, "label": str} in logical (1x) coordinates, or None."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None

        try:
            import cv2
            img = cv2.imread(screenshot_path)
            if img is None:
                return None
            h, w = img.shape[:2]
            # Use logical resolution for coordinates
            logical_w, logical_h = 1920, 1080
            if w > 2000:
                img = cv2.resize(img, (logical_w, logical_h))

            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            b64 = base64.b64encode(buf).decode("utf-8")

            import urllib.request
            body = json.dumps({
                "model": "gpt-4o",
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Find the UI element labeled \"{target}\" in this screenshot. "
                                f"The image is {logical_w}x{logical_h} pixels. "
                                f"Return ONLY a JSON object with the center coordinates: "
                                f'{{\"x\": <number>, \"y\": <number>, \"label\": \"<exact text you see>\"}}\n'
                                f"If the element is not visible, return: {{\"not_found\": true}}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"},
                        },
                    ],
                }],
                "max_tokens": 100,
            }).encode("utf-8")

            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                result = json.loads(resp.read().decode("utf-8"))

            text = result["choices"][0]["message"]["content"].strip()
            # Extract JSON from response (might be wrapped in markdown)
            json_match = re.search(r"\{[^}]+\}", text)
            if not json_match:
                return None
            data = json.loads(json_match.group())
            if data.get("not_found"):
                return None
            if "x" in data and "y" in data:
                return {
                    "x": int(data["x"]),
                    "y": int(data["y"]),
                    "label": data.get("label", target),
                    "source": "vision",
                }
        except Exception:
            return None
        return None

    def _sleep_ms(self, ms: int) -> None:
        if ms > 0:
            time.sleep(ms / 1000.0)

    def _release_all_modifiers(self) -> None:
        for keycode in [55, 56, 58, 59, 54, 57, 61, 62]:
            up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def _click(self, x: int, y: int) -> None:
        point = (x, y)
        down = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseDown, point, Quartz.kCGMouseButtonLeft
        )
        up = Quartz.CGEventCreateMouseEvent(
            None, Quartz.kCGEventLeftMouseUp, point, Quartz.kCGMouseButtonLeft
        )
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

    def _double_click(self, x: int, y: int) -> None:
        self._click(x, y)
        time.sleep(0.06)
        self._click(x, y)

    def _type_text(self, text: str) -> None:
        self._release_all_modifiers()
        for ch in text:
            down = Quartz.CGEventCreateKeyboardEvent(None, 0, True)
            Quartz.CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            Quartz.CGEventSetFlags(down, 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)

            up = Quartz.CGEventCreateKeyboardEvent(None, 0, False)
            Quartz.CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            Quartz.CGEventSetFlags(up, 0)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            time.sleep(0.05)

    def _press_key_combo(self, combo: str) -> None:
        parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
        if not parts:
            raise ValueError("Invalid key combo")

        key_name = parts[-1]
        modifiers = parts[:-1]

        if key_name not in KEY_CODES:
            raise ValueError(f"Unknown key '{key_name}'")

        # Map modifier names to their physical keycodes
        MOD_KEYCODES = {"cmd": 55, "shift": 56, "alt": 58, "ctrl": 59}

        keycode = KEY_CODES[key_name]

        if not modifiers:
            # Simple key press
            down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
        else:
            # Press modifier keys physically, then the action key, then release all.
            # This is needed for combos like Alt+Tab which require the modifier
            # to be held while the key is pressed.
            flags = 0
            for mod in modifiers:
                if mod not in MOD_FLAGS:
                    raise ValueError(f"Unknown modifier '{mod}'")
                flags |= MOD_FLAGS[mod]
                # Physically press modifier key down
                if mod in MOD_KEYCODES:
                    md = Quartz.CGEventCreateKeyboardEvent(None, MOD_KEYCODES[mod], True)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, md)
            time.sleep(0.02)

            # Press action key with flags
            down = Quartz.CGEventCreateKeyboardEvent(None, keycode, True)
            Quartz.CGEventSetFlags(down, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            time.sleep(0.02)
            up = Quartz.CGEventCreateKeyboardEvent(None, keycode, False)
            Quartz.CGEventSetFlags(up, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
            time.sleep(0.02)

            # Release modifier keys
            for mod in modifiers:
                if mod in MOD_KEYCODES:
                    mu = Quartz.CGEventCreateKeyboardEvent(None, MOD_KEYCODES[mod], False)
                    Quartz.CGEventPost(Quartz.kCGHIDEventTap, mu)

    def _scroll(self, amount: int) -> None:
        # Positive is up, negative is down in Quartz scroll wheel event.
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, amount)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def _verify_delta(self, prev_gray: Optional[np.ndarray]) -> Tuple[Dict[str, Any], np.ndarray]:
        analysis = self._scan_now()
        new_gray = analysis["logical_gray"]
        if prev_gray is None or prev_gray.shape != new_gray.shape:
            return {"changed": True, "delta": 1.0}, new_gray

        delta = float(np.mean(np.abs(prev_gray.astype(np.float32) - new_gray.astype(np.float32))) / 255.0)
        return {"changed": delta > 0.01, "delta": round(delta, 4)}, new_gray

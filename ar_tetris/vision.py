from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Final

import cv2
import numpy as np


@dataclass(frozen=True)
class VisionObservation:
    mode: str  # "marker" | "mediapipe_tasks"
    pointer_xy: tuple[float, float] | None  # normalized (x,y) in [0..1]
    hand_landmarks: list[np.ndarray]  # list of (21,3) normalized landmarks, if available
    debug: str = ""
    marker_mask_small: np.ndarray | None = None  # uint8, for PiP debug

    @property
    def hand_count(self) -> int:
        return len(self.hand_landmarks)


@dataclass(frozen=True)
class ActionSet:
    move_left: bool = False
    move_right: bool = False
    rotate: bool = False
    hard_drop: bool = False
    soft_drop: bool = False
    toggle_pause: bool = False
    restart: bool = False
    debug: str = ""


class VisionTracker:
    def __init__(self) -> None:
        self._tasks = _maybe_create_mediapipe_tasks_landmarker()
        self._marker = MarkerTracker()

    def detect(self, bgr_frame: np.ndarray, *, now: float) -> VisionObservation:
        if self._tasks is not None:
            return self._tasks.detect(bgr_frame, now=now)
        return self._marker.detect(bgr_frame)


class GestureControls:
    """
    CV-only controls.

    Default (marker):
      - Left/right: pointer X zone
      - Rotate: upward flick
      - Hard drop: downward flick
      - Soft drop: pointer low in frame
      - Pause: hold pointer in top-center
      - Restart (game over): hold pointer in bottom-center
    """

    def __init__(self) -> None:
        self._last_move_t = 0.0
        self._last_rotate_t = 0.0
        self._last_drop_t = 0.0
        self._last_pause_t = 0.0
        self._pause_hold_start: float | None = None
        self._restart_hold_start: float | None = None

        self._prev_pointer: tuple[float, float] | None = None
        self._prev_pointer_t: float | None = None

        self._pinched = False
        self._fist_start: float | None = None

        self.move_cooldown_sec = 0.12
        self.rotate_cooldown_sec = 0.25
        self.drop_cooldown_sec = 0.35
        self.pause_cooldown_sec = 0.8
        self.pause_hold_sec = 0.65
        self.restart_hold_sec = 0.9

        self._flick_vy_thresh = 1.10  # normalized units per second
        self._fist_hold_sec = 0.16

    def actions(
        self,
        obs: VisionObservation,
        *,
        now: float,
        frame_shape: tuple[int, int, int],
        game_over: bool,
        paused: bool,
    ) -> ActionSet:
        if obs.hand_count >= 2:
            two_open = _is_open_hand(obs.hand_landmarks[0]) and _is_open_hand(obs.hand_landmarks[1])
            if not two_open:
                return ActionSet(debug="2 hands (not open)")
            if (now - self._last_pause_t) >= self.pause_cooldown_sec:
                self._last_pause_t = now
                return ActionSet(toggle_pause=True, debug="pause (2 open hands)")
            return ActionSet(debug="2 open hands")

        if obs.hand_count == 1:
            return self._hand_actions(obs.hand_landmarks[0], now=now, game_over=game_over, paused=paused)

        p = obs.pointer_xy
        if p is None:
            self._prev_pointer = None
            self._prev_pointer_t = None
            self._pause_hold_start = None
            self._restart_hold_start = None
            return ActionSet(debug="no input")

        px, py = p
        soft_drop = py > 0.70

        move_left = False
        move_right = False
        if now - self._last_move_t >= self.move_cooldown_sec:
            if px < 0.42:
                move_left = True
                self._last_move_t = now
            elif px > 0.58:
                move_right = True
                self._last_move_t = now

        rotate = False
        hard_drop = False
        vy = self._pointer_vy(p, now=now)
        if vy is not None:
            if (vy <= -self._flick_vy_thresh) and (now - self._last_rotate_t >= self.rotate_cooldown_sec):
                rotate = True
                self._last_rotate_t = now
            if (vy >= self._flick_vy_thresh) and (now - self._last_drop_t >= self.drop_cooldown_sec):
                hard_drop = True
                self._last_drop_t = now

        toggle_pause = False
        in_pause_zone = (0.44 <= px <= 0.56) and (py <= 0.16)
        if in_pause_zone:
            if self._pause_hold_start is None:
                self._pause_hold_start = now
            elif (now - self._pause_hold_start) >= self.pause_hold_sec:
                toggle_pause = True
                self._pause_hold_start = None
        else:
            self._pause_hold_start = None

        restart = False
        if game_over:
            in_restart_zone = (0.40 <= px <= 0.60) and (py >= 0.84)
            if in_restart_zone:
                if self._restart_hold_start is None:
                    self._restart_hold_start = now
                elif (now - self._restart_hold_start) >= self.restart_hold_sec:
                    restart = True
                    self._restart_hold_start = None
            else:
                self._restart_hold_start = None

        move_dbg = []
        if move_left:
            move_dbg.append("left")
        if move_right:
            move_dbg.append("right")
        if rotate:
            move_dbg.append("rot")
        if hard_drop:
            move_dbg.append("drop")
        if toggle_pause:
            move_dbg.append("pause")
        if soft_drop:
            move_dbg.append("soft")
        if restart:
            move_dbg.append("restart")
        dbg = "marker" if not move_dbg else "marker: " + " ".join(move_dbg)
        return ActionSet(
            move_left=move_left,
            move_right=move_right,
            rotate=rotate,
            hard_drop=hard_drop,
            soft_drop=soft_drop,
            toggle_pause=toggle_pause,
            restart=restart,
            debug=dbg,
        )

    def _pointer_vy(self, p: tuple[float, float], *, now: float) -> float | None:
        if self._prev_pointer is None or self._prev_pointer_t is None:
            self._prev_pointer = p
            self._prev_pointer_t = now
            return None

        dt = now - self._prev_pointer_t
        if dt <= 1e-6:
            return None

        vy = (p[1] - self._prev_pointer[1]) / dt
        self._prev_pointer = p
        self._prev_pointer_t = now
        return vy

    def _hand_actions(self, lm: np.ndarray, *, now: float, game_over: bool, paused: bool) -> ActionSet:
        # Hand-based gestures (MediaPipe Tasks landmarks)
        idx_tip_x = float(lm[8, 0])
        palm_y = float(lm[0, 1])
        soft_drop = palm_y > 0.70

        move_left = False
        move_right = False
        # More playable "repeat rate": move faster when your finger is farther from center.
        strength = abs(idx_tip_x - 0.5)
        cooldown = self.move_cooldown_sec
        if strength > 0.25:
            cooldown *= 0.55
        elif strength > 0.16:
            cooldown *= 0.75

        if now - self._last_move_t >= cooldown:
            if idx_tip_x < 0.42:
                move_left = True
                self._last_move_t = now
            elif idx_tip_x > 0.58:
                move_right = True
                self._last_move_t = now

        rotate = False
        pinched_now = _is_pinch(lm)
        if pinched_now and (not self._pinched) and (now - self._last_rotate_t >= self.rotate_cooldown_sec):
            rotate = True
            self._last_rotate_t = now
        self._pinched = pinched_now

        hard_drop = False
        fist_now = _is_fist(lm)
        if fist_now:
            if self._fist_start is None:
                self._fist_start = now
            elif (now - self._fist_start) >= self._fist_hold_sec and (now - self._last_drop_t >= self.drop_cooldown_sec):
                hard_drop = True
                self._last_drop_t = now
                self._fist_start = None
        else:
            self._fist_start = None

        restart = False
        # Restart: one open hand held steady.
        if game_over or paused:
            if _is_open_hand(lm):
                if self._restart_hold_start is None:
                    self._restart_hold_start = now
                elif (now - self._restart_hold_start) >= self.restart_hold_sec:
                    restart = True
                    self._restart_hold_start = None
            else:
                self._restart_hold_start = None

        debug_bits = []
        if move_left:
            debug_bits.append("left")
        if move_right:
            debug_bits.append("right")
        if rotate:
            debug_bits.append("rot")
        if hard_drop:
            debug_bits.append("drop")
        if pinched_now and not rotate:
            debug_bits.append("pinch")
        if fist_now and not hard_drop:
            debug_bits.append("fist")
        if soft_drop:
            debug_bits.append("soft")
        if restart:
            debug_bits.append("restart")
        dbg = "hand" if not debug_bits else "hand: " + " ".join(debug_bits)
        return ActionSet(
            move_left=move_left,
            move_right=move_right,
            rotate=rotate,
            hard_drop=hard_drop,
            soft_drop=soft_drop,
            restart=restart,
            debug=dbg,
        )


class MarkerTracker:
    """
    Tracks a bright green object as a "pointer".

    Works without ML models and keeps the project runnable in environments where
    MediaPipe solutions / task models aren’t available.
    """

    _KERNEL: Final[np.ndarray] = np.ones((7, 7), dtype=np.uint8)

    def __init__(self) -> None:
        # Default HSV range for bright green.
        self.h_min = 40
        self.h_max = 85
        self.s_min = 80
        self.s_max = 255
        self.v_min = 80
        self.v_max = 255
        self.min_area = 1200

    def detect(self, bgr_frame: np.ndarray) -> VisionObservation:
        hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
        lower = (self.h_min, self.s_min, self.v_min)
        upper = (self.h_max, self.s_max, self.v_max)
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._KERNEL)
        mask_small = cv2.resize(mask, (160, 90), interpolation=cv2.INTER_NEAREST)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return VisionObservation(mode="marker", pointer_xy=None, hand_landmarks=[], debug="marker: no contours", marker_mask_small=mask_small)

        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < self.min_area:
            return VisionObservation(
                mode="marker",
                pointer_xy=None,
                hand_landmarks=[],
                debug=f"marker: area {area:.0f} < {self.min_area}",
                marker_mask_small=mask_small,
            )

        m = cv2.moments(contour)
        if m["m00"] == 0:
            return VisionObservation(mode="marker", pointer_xy=None, hand_landmarks=[], debug="marker: bad moments", marker_mask_small=mask_small)

        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        h, w = bgr_frame.shape[:2]
        px = float(np.clip(cx / max(1, w), 0.0, 1.0))
        py = float(np.clip(cy / max(1, h), 0.0, 1.0))
        return VisionObservation(
            mode="marker",
            pointer_xy=(px, py),
            hand_landmarks=[],
            debug=f"marker: ok area {area:.0f}",
            marker_mask_small=mask_small,
        )


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


def _finger_extended(lm: np.ndarray, tip: int, pip: int) -> bool:
    # Image coordinates: y increases downward; extended finger usually has tip above pip.
    return float(lm[tip, 1]) < float(lm[pip, 1])


def _is_fist(lm: np.ndarray) -> bool:
    idx = _finger_extended(lm, 8, 6)
    mid = _finger_extended(lm, 12, 10)
    ring = _finger_extended(lm, 16, 14)
    pinky = _finger_extended(lm, 20, 18)
    return not (idx or mid or ring or pinky)


def _is_open_hand(lm: np.ndarray) -> bool:
    idx = _finger_extended(lm, 8, 6)
    mid = _finger_extended(lm, 12, 10)
    ring = _finger_extended(lm, 16, 14)
    pinky = _finger_extended(lm, 20, 18)
    return idx and mid and ring and pinky


def _is_pinch(lm: np.ndarray) -> bool:
    # Thumb tip (4) to Index tip (8)
    d = _dist(lm[4], lm[8])
    # Normalize by hand scale (wrist to middle MCP)
    scale = max(1e-6, _dist(lm[0], lm[9]))
    return (d / scale) < 0.35


def _maybe_create_mediapipe_tasks_landmarker() -> "MediaPipeTasksLandmarker | None":
    env_path = os.environ.get("AR_TETRIS_HAND_MODEL")
    if env_path and os.path.exists(env_path):
        model_path = env_path
    else:
        # Default repo location.
        model_path = str((Path(__file__).resolve().parent / "assets" / "hand_landmarker.task"))
        if not os.path.exists(model_path):
            return None
    try:
        return MediaPipeTasksLandmarker(model_path=model_path)
    except Exception:  # noqa: BLE001
        return None


class MediaPipeTasksLandmarker:
    def __init__(self, *, model_path: str) -> None:
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
        from mediapipe.tasks.python.vision.core.image import Image
        from mediapipe.tasks.python.vision.core.image import ImageFormat

        self._Image = Image
        self._ImageFormat = ImageFormat

        base_options = BaseOptions(model_asset_path=model_path)
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._last_ts_ms = 0
        self._model_path = model_path

    def detect(self, bgr_frame: np.ndarray, *, now: float) -> VisionObservation:
        # VIDEO mode wants a monotonically increasing timestamp in ms.
        ts_ms = int(now * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        rgb = bgr_frame[:, :, ::-1]
        mp_image = self._Image(image_format=self._ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_image, ts_ms)

        hand_landmarks: list[np.ndarray] = []
        if getattr(res, "hand_landmarks", None):
            for hand in res.hand_landmarks:
                arr = np.zeros((21, 3), dtype=np.float32)
                for i, lm in enumerate(hand):
                    arr[i] = (lm.x, lm.y, getattr(lm, "z", 0.0))
                hand_landmarks.append(arr)

        pointer = None
        if hand_landmarks:
            # Use index finger tip as pointer.
            pointer = (float(hand_landmarks[0][8, 0]), float(hand_landmarks[0][8, 1]))
        dbg = f"mp: hands {len(hand_landmarks)} model {os.path.basename(self._model_path)}"
        return VisionObservation(mode="mediapipe_tasks", pointer_xy=pointer, hand_landmarks=hand_landmarks, debug=dbg)

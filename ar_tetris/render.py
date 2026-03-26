from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ar_tetris.tetris import BOARD_H, BOARD_W, COLORS_BGR, ID_TO_KIND, TETROMINOES, TetrisGame
from ar_tetris.vision import ActionSet, VisionObservation


@dataclass(frozen=True)
class UiTheme:
    panel_alpha: float = 0.55
    glass_blur: int = 9
    bg: tuple[int, int, int] = (20, 20, 26)
    text: tuple[int, int, int] = (235, 235, 245)
    subtext: tuple[int, int, int] = (180, 180, 190)
    accent: tuple[int, int, int] = (120, 180, 255)
    danger: tuple[int, int, int] = (60, 80, 255)
    grid: tuple[int, int, int] = (45, 45, 55)
    debug_green: tuple[int, int, int] = (0, 255, 0)
    debug_shadow: tuple[int, int, int] = (0, 0, 0)


HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _blend_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], alpha: float) -> None:
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y0, y1 = max(0, y0), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    overlay = img[y0:y1, x0:x1].copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, img[y0:y1, x0:x1], 1.0 - alpha, 0.0, dst=img[y0:y1, x0:x1])


def _put_text(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _cell_to_px(board_x: int, board_y: int, origin: tuple[int, int], cell: int) -> tuple[int, int]:
    ox, oy = origin
    return (ox + board_x * cell, oy + board_y * cell)


def _draw_board(
    img: np.ndarray,
    *,
    origin: tuple[int, int],
    cell: int,
    game: TetrisGame,
    theme: UiTheme,
) -> None:
    ox, oy = origin
    w_px = BOARD_W * cell
    h_px = BOARD_H * cell

    # Glass panel
    _blend_rect(img, ox - 14, oy - 14, ox + w_px + 14, oy + h_px + 14, theme.bg, theme.panel_alpha)
    cv2.rectangle(img, (ox - 14, oy - 14), (ox + w_px + 14, oy + h_px + 14), theme.grid, 1, cv2.LINE_AA)

    # Grid
    for x in range(BOARD_W + 1):
        px = ox + x * cell
        cv2.line(img, (px, oy), (px, oy + h_px), theme.grid, 1, cv2.LINE_AA)
    for y in range(BOARD_H + 1):
        py = oy + y * cell
        cv2.line(img, (ox, py), (ox + w_px, py), theme.grid, 1, cv2.LINE_AA)

    # Locked blocks
    board = game.state.board
    for y in range(BOARD_H):
        for x in range(BOARD_W):
            pid = int(board[y, x])
            if pid == 0:
                continue
            kind = ID_TO_KIND[pid]
            color = COLORS_BGR[kind]
            x0, y0 = _cell_to_px(x, y, origin, cell)
            _blend_rect(img, x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, color, 0.88)

    # Active piece + ghost
    a = game.state.active
    g = game.ghost_piece()
    shape = a.shape
    color = COLORS_BGR[a.kind]

    if (g.x, g.y) != (a.x, a.y):
        gshape = g.shape
        for r in range(gshape.shape[0]):
            for c in range(gshape.shape[1]):
                if gshape[r, c] == 0:
                    continue
                x0, y0 = _cell_to_px(g.x + c, g.y + r, origin, cell)
                _blend_rect(img, x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, theme.text, 0.10)
                cv2.rectangle(img, (x0 + 2, y0 + 2), (x0 + cell - 2, y0 + cell - 2), theme.text, 1, cv2.LINE_AA)
    for r in range(shape.shape[0]):
        for c in range(shape.shape[1]):
            if shape[r, c] == 0:
                continue
            x0, y0 = _cell_to_px(a.x + c, a.y + r, origin, cell)
            _blend_rect(img, x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, color, 0.98)
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x0 + cell - 1, y0 + cell - 1), (255, 255, 255), 1, cv2.LINE_AA)


def _draw_next(img: np.ndarray, *, x: int, y: int, game: TetrisGame, theme: UiTheme) -> None:
    _put_text(img, "NEXT", (x, y), scale=0.65, color=theme.subtext, thickness=2)
    kind = game.state.next_kind
    shape = TETROMINOES[kind][0]
    cell = 22
    box_w = 6 * cell
    box_h = 6 * cell
    _blend_rect(img, x, y + 10, x + box_w, y + 10 + box_h, theme.bg, theme.panel_alpha)
    cv2.rectangle(img, (x, y + 10), (x + box_w, y + 10 + box_h), theme.grid, 1, cv2.LINE_AA)

    sx = x + (box_w - shape.shape[1] * cell) // 2
    sy = y + 10 + (box_h - shape.shape[0] * cell) // 2
    color = COLORS_BGR[kind]
    for r in range(shape.shape[0]):
        for c in range(shape.shape[1]):
            if shape[r, c] == 0:
                continue
            _blend_rect(img, sx + c * cell + 1, sy + r * cell + 1, sx + (c + 1) * cell - 1, sy + (r + 1) * cell - 1, color, 0.92)


def _draw_hud(img: np.ndarray, *, x: int, y: int, game: TetrisGame, theme: UiTheme, actions: ActionSet) -> None:
    _blend_rect(img, x - 12, y - 12, x + 320, y + 178, theme.bg, theme.panel_alpha)
    cv2.rectangle(img, (x - 12, y - 12), (x + 320, y + 178), theme.grid, 1, cv2.LINE_AA)
    score = f"{game.state.score:,}"
    _put_text(img, "AR TETRIS", (x, y), scale=0.9, color=theme.text, thickness=2)
    _put_text(img, f"SCORE  {score}", (x, y + 34), scale=0.65, color=theme.text, thickness=2)
    _put_text(img, f"LINES  {game.state.lines}", (x, y + 60), scale=0.65, color=theme.subtext, thickness=2)
    _put_text(img, f"LEVEL  {game.state.level}", (x, y + 86), scale=0.65, color=theme.subtext, thickness=2)

    hint_y = y + 120
    _put_text(img, "Move: index left/right", (x, hint_y), scale=0.52, color=theme.subtext, thickness=1)
    _put_text(img, "Rotate: pinch  Drop: fist  Pause: 2 open hands", (x, hint_y + 20), scale=0.52, color=theme.subtext, thickness=1)

    if game.state.paused:
        _put_text(img, "PAUSED", (x, hint_y + 52), scale=0.72, color=theme.accent, thickness=2)
    if game.state.game_over:
        _put_text(img, "GAME OVER", (x, hint_y + 52), scale=0.72, color=theme.danger, thickness=2)
        _put_text(img, "Restart: hold open hand", (x, hint_y + 74), scale=0.52, color=theme.subtext, thickness=1)

    if actions.soft_drop and not game.state.game_over and not game.state.paused:
        _put_text(img, "SOFT DROP", (x, hint_y + 52), scale=0.6, color=theme.accent, thickness=2)


def _draw_vision_debug(img: np.ndarray, obs: VisionObservation, theme: UiTheme) -> None:
    for lm in obs.hand_landmarks:
        for a, b in HAND_CONNECTIONS:
            ax = int(lm[a, 0] * img.shape[1])
            ay = int(lm[a, 1] * img.shape[0])
            bx = int(lm[b, 0] * img.shape[1])
            by = int(lm[b, 1] * img.shape[0])
            cv2.line(img, (ax, ay), (bx, by), theme.debug_shadow, 6, cv2.LINE_AA)
            cv2.line(img, (ax, ay), (bx, by), theme.debug_green, 3, cv2.LINE_AA)

        for i in range(lm.shape[0]):
            cx = int(lm[i, 0] * img.shape[1])
            cy = int(lm[i, 1] * img.shape[0])
            cv2.circle(img, (cx, cy), 6 if i in (4, 8) else 5, theme.debug_shadow, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), 4 if i in (4, 8) else 3, theme.debug_green, -1, cv2.LINE_AA)

    if obs.pointer_xy is not None:
        cx = int(obs.pointer_xy[0] * img.shape[1])
        cy = int(obs.pointer_xy[1] * img.shape[0])
        cv2.circle(img, (cx, cy), 14, theme.debug_shadow, 5, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 14, theme.debug_green, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 4, theme.debug_green, -1, cv2.LINE_AA)


def render_frame(
    frame_bgr: np.ndarray,
    *,
    game: TetrisGame,
    obs: VisionObservation,
    theme: UiTheme,
    actions: ActionSet,
) -> np.ndarray:
    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # Subtle vignette
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    rr /= max(1.0, rr.max())
    vign = (1.0 - 0.25 * (rr**1.6)).clip(0.0, 1.0)
    img = (img.astype(np.float32) * vign[..., None]).astype(np.uint8)

    # Layout: board left-ish, HUD right.
    cell = int(_clamp(min(w, h) / 26, 22, 38))
    board_w_px = BOARD_W * cell
    board_h_px = BOARD_H * cell
    hud_w = 320
    gap = 34
    total_w = board_w_px + gap + hud_w

    board_x = int((w - total_w) * 0.5)
    board_y = int((h - board_h_px) * 0.5)

    # Keep on-screen.
    board_x = int(_clamp(board_x, 10, max(10, w - board_w_px - hud_w - 10)))
    board_y = int(_clamp(board_y, 10, max(10, h - board_h_px - 10)))

    _draw_board(img, origin=(board_x, board_y), cell=cell, game=game, theme=theme)

    hud_x = board_x + board_w_px + gap
    hud_y = board_y + 4
    _draw_hud(img, x=hud_x, y=hud_y, game=game, theme=theme, actions=actions)
    _draw_next(img, x=hud_x, y=hud_y + 260, game=game, theme=theme)

    # Control zones indicator (for moving)
    left_x = int(0.42 * w)
    right_x = int(0.58 * w)
    cv2.line(img, (left_x, 0), (left_x, h), (60, 60, 70), 1, cv2.LINE_AA)
    cv2.line(img, (right_x, 0), (right_x, h), (60, 60, 70), 1, cv2.LINE_AA)
    _put_text(img, "L", (left_x - 18, 26), scale=0.7, color=theme.subtext, thickness=2)
    _put_text(img, "R", (right_x + 8, 26), scale=0.7, color=theme.subtext, thickness=2)

    # Marker-only zones (still useful as a visual guide).
    pause_x0, pause_x1 = int(0.44 * w), int(0.56 * w)
    pause_y0, pause_y1 = int(0.02 * h), int(0.16 * h)
    _blend_rect(img, pause_x0, pause_y0, pause_x1, pause_y1, theme.bg, 0.25)
    cv2.rectangle(img, (pause_x0, pause_y0), (pause_x1, pause_y1), theme.grid, 1, cv2.LINE_AA)
    _put_text(img, "PAUSE", (pause_x0 + 6, pause_y1 - 10), scale=0.5, color=theme.subtext, thickness=1)

    if game.state.game_over:
        r_x0, r_x1 = int(0.40 * w), int(0.60 * w)
        r_y0, r_y1 = int(0.84 * h), int(0.98 * h)
        _blend_rect(img, r_x0, r_y0, r_x1, r_y1, theme.bg, 0.25)
        cv2.rectangle(img, (r_x0, r_y0), (r_x1, r_y1), theme.grid, 1, cv2.LINE_AA)
        _put_text(img, "RESTART", (r_x0 + 6, r_y0 + 26), scale=0.6, color=theme.subtext, thickness=2)

    _put_text(img, f"CV: {obs.mode}", (12, h - 16), scale=0.55, color=theme.subtext, thickness=1)
    status = f"{obs.debug} | hands {obs.hand_count}"
    if obs.pointer_xy is not None:
        status += f" | p=({obs.pointer_xy[0]:.2f},{obs.pointer_xy[1]:.2f})"
    _put_text(img, status, (120, h - 16), scale=0.55, color=theme.subtext, thickness=1)
    if actions.debug:
        _put_text(img, actions.debug, (120, h - 38), scale=0.6, color=theme.text, thickness=2)

    if obs.marker_mask_small is not None and obs.mode == "marker":
        pip = cv2.cvtColor(obs.marker_mask_small, cv2.COLOR_GRAY2BGR)
        pip_h, pip_w = pip.shape[:2]
        x0 = w - pip_w - 12
        y0 = h - pip_h - 12
        _blend_rect(img, x0 - 6, y0 - 6, x0 + pip_w + 6, y0 + pip_h + 6, theme.bg, 0.55)
        img[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
        cv2.rectangle(img, (x0, y0), (x0 + pip_w, y0 + pip_h), theme.grid, 1, cv2.LINE_AA)
        _put_text(img, "mask", (x0 + 6, y0 + 18), scale=0.55, color=theme.subtext, thickness=1)
    _draw_vision_debug(img, obs, theme)
    return img

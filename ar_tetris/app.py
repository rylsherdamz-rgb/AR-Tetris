from __future__ import annotations

import errno
import os
import time

import cv2

from ar_tetris.render import UiTheme, render_frame
from ar_tetris.tetris import GameConfig, TetrisGame
from ar_tetris.vision import GestureControls, VisionTracker


def run(
    *,
    camera_index: int,
    video_path: str | None,
    frame_width: int,
    frame_height: int,
    target_fps: int,
    mirror: bool,
) -> None:
    tracker = VisionTracker()
    controls = GestureControls()
    game = TetrisGame(GameConfig())
    theme = UiTheme()

    cap = cv2.VideoCapture(video_path if video_path else camera_index)
    if not cap.isOpened():
        if not video_path:
            try:
                os.open(f"/dev/video{camera_index}", os.O_RDWR)
            except OSError as exc:
                if exc.errno == errno.EACCES:
                    raise SystemExit(
                        f"Could not open camera index {camera_index} (permission denied opening /dev/video{camera_index}).\n\n"
                        "Common fixes:\n"
                        "- If running inside Docker/Devcontainer: start it with camera access (e.g. --device=/dev/video0).\n"
                        "- If running in a restricted sandbox: use the Django web version (browser camera access) instead.\n"
                        "- Or run the desktop app on your host (not inside the sandbox).\n\n"
                        "Web version: python web/manage.py runserver"
                    ) from exc
            except Exception:  # noqa: BLE001
                pass
        src = video_path if video_path else f"camera index {camera_index}"
        raise SystemExit(f"Could not open {src}. Try a different --camera index or use --video <path>.")

    if not video_path:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        cap.set(cv2.CAP_PROP_FPS, target_fps)

    window_name = "AR Tetris"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_time = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if mirror:
            frame = cv2.flip(frame, 1)

        now = time.monotonic()
        dt = max(0.0, min(0.1, now - last_time))
        last_time = now

        obs = tracker.detect(frame, now=now)
        actions = controls.actions(
            obs,
            now=now,
            frame_shape=frame.shape,
            game_over=game.state.game_over,
            paused=game.state.paused,
        )

        if actions.toggle_pause:
            game.toggle_pause()
        if actions.restart:
            game.reset()

        if not game.state.paused and not game.state.game_over:
            if actions.move_left:
                game.try_move(dx=-1)
            if actions.move_right:
                game.try_move(dx=1)
            if actions.rotate:
                game.try_rotate()
            if actions.hard_drop:
                game.hard_drop()

            game.set_soft_drop(actions.soft_drop)
            game.update(dt)

        out = render_frame(frame, game=game, obs=obs, theme=theme, actions=actions)
        cv2.imshow(window_name, out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

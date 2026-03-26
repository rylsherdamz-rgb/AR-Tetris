from __future__ import annotations

import argparse

from ar_tetris.app import run


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AR Tetris (computer-vision only)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--video", type=str, default="", help="Optional path to a video file instead of a live camera")
    parser.add_argument("--list-cameras", action="store_true", help="Probe camera indices and exit")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--fps", type=int, default=30, help="Capture FPS target (default: 30)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable selfie mirroring")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.list_cameras:
        import cv2

        found = []
        for i in range(0, 10):
            cap = cv2.VideoCapture(i)
            ok = cap.isOpened()
            if ok:
                found.append(i)
            cap.release()
        if found:
            print("OpenCV can open camera indices:", ", ".join(map(str, found)))
        else:
            print("OpenCV could not open any camera indices 0..9.")
        return

    run(
        camera_index=args.camera,
        video_path=args.video or None,
        frame_width=args.width,
        frame_height=args.height,
        target_fps=args.fps,
        mirror=not args.no_mirror,
    )


if __name__ == "__main__":
    main()

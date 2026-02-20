# Live Puzzle Game – main.py
# MediaPipe 0.10.x Tasks API (no mp.solutions)

import cv2
import numpy as np
import os
import tempfile
import urllib.request

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe import Image, ImageFormat

from puzzle_ui import PuzzleUI

# ──────────────────────────────────────────────────────────────────────────────
# Download model once
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(tempfile.gettempdir(), "hand_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmarker model …")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


# ──────────────────────────────────────────────────────────────────────────────
# Hand detector  (IMAGE mode – simplest, works per-frame)
# ──────────────────────────────────────────────────────────────────────────────
_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        _ensure_model()
        opts = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        _detector = HandLandmarker.create_from_options(opts)
    return _detector


def detect_hands(bgr_frame):
    """
    Returns list of hand-landmark lists.
    Each hand is a list of 21 (x_px, y_px) tuples.
    """
    h, w = bgr_frame.shape[:2]
    rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    mp_img = Image(image_format=ImageFormat.SRGB, data=rgb)
    result = _get_detector().detect(mp_img)
    out = []
    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            out.append([(int(lm.x * w), int(lm.y * h)) for lm in hand])
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────
_PALM_CON = [0, 1, 2, 5, 9, 13, 17, 0]


def draw_skeleton(frame, lm_list, color=(57, 255, 20)):
    for x, y in lm_list:
        cv2.circle(frame, (x, y), 3, color, -1)
    for i in range(len(_PALM_CON) - 1):
        cv2.line(frame, lm_list[_PALM_CON[i]], lm_list[_PALM_CON[i+1]], color, 2)
    for tip in [4, 8, 12, 16, 20]:
        cv2.line(frame, lm_list[0], lm_list[tip], color, 1)


def is_pinching(lm, threshold=42):
    x4, y4 = lm[4]
    x8, y8 = lm[8]
    return np.hypot(x4 - x8, y4 - y8) < threshold


# ──────────────────────────────────────────────────────────────────────────────
# Congratulations screen
# ──────────────────────────────────────────────────────────────────────────────
def show_congratulations(window_name, win_w=800, win_h=800):
    """Animated end screen. Returns 'reset' or 'exit'."""
    cx, cy = win_w // 2, win_h // 2

    reset_btn = (cx - 230, cy + 100, cx - 20,  cy + 165)
    exit_btn  = (cx + 20,  cy + 100, cx + 230, cy + 165)

    rng   = np.random.default_rng(99)
    c_pos = [(int(rng.integers(0, win_w)), int(rng.integers(0, win_h))) for _ in range(150)]
    c_col = [(int(rng.integers(80, 255)), int(rng.integers(80, 255)), int(rng.integers(80, 255)))
             for _ in range(150)]
    c_rad = [int(rng.integers(3, 10)) for _ in range(150)]

    # Pre-build gradient background
    bg = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    for row in range(win_h):
        t = row / win_h
        bg[row, :] = (int(8 + 22 * t), int(4 + 12 * t), int(25 + 45 * t))

    choice   = [None]
    frame_n  = 0
    font_d   = cv2.FONT_HERSHEY_DUPLEX
    font_s   = cv2.FONT_HERSHEY_SIMPLEX

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        rx1, ry1, rx2, ry2 = reset_btn
        ex1, ey1, ex2, ey2 = exit_btn
        if rx1 <= x <= rx2 and ry1 <= y <= ry2:
            choice[0] = 'reset'
        elif ex1 <= x <= ex2 and ey1 <= y <= ey2:
            choice[0] = 'exit'

    cv2.setMouseCallback(window_name, on_mouse)

    while choice[0] is None:
        overlay = bg.copy()

        # confetti drift
        shift = (frame_n * 3) % win_h
        for i, (px, py) in enumerate(c_pos):
            cv2.circle(overlay, (px, (py + shift) % win_h), c_rad[i], c_col[i], -1)

        # trophy
        tx, ty = cx, cy - 205
        cv2.circle(overlay,    (tx, ty),             42, (0, 200, 255), -1)
        cv2.rectangle(overlay, (tx-30, ty),           (tx+30, ty+52),  (0, 200, 255), -1)
        cv2.rectangle(overlay, (tx-11, ty+52),        (tx+11, ty+72),  (0, 155, 210), -1)
        cv2.rectangle(overlay, (tx-33, ty+72),        (tx+33, ty+84),  (0, 200, 255), -1)
        cv2.ellipse(overlay,   (tx-13, ty-11), (10, 19), -30, 0, 180, (100, 245, 255), -1)

        # orbiting stars
        for a in range(0, 360, 45):
            rad = np.radians(a + frame_n * 4)
            cv2.circle(overlay,
                       (int(tx + 62 * np.cos(rad)), int(ty + 62 * np.sin(rad))),
                       4, (255, 220, 50), -1)

        # CONGRATULATIONS
        title = "CONGRATULATIONS!"
        (tw, th), _ = cv2.getTextSize(title, font_d, 1.3, 3)
        cv2.putText(overlay, title, ((win_w - tw) // 2, cy - 70),
                    font_d, 1.3, (0, 220, 255), 3, cv2.LINE_AA)

        # Game is Complete
        sub = "Game is Complete !"
        (sw, _), _ = cv2.getTextSize(sub, font_d, 0.88, 2)
        cv2.putText(overlay, sub, ((win_w - sw) // 2, cy - 20),
                    font_d, 0.88, (255, 255, 200), 2, cv2.LINE_AA)

        cv2.line(overlay, (cx - 200, cy + 12), (cx + 200, cy + 12), (0, 200, 255), 2)

        # Reset button (green)
        rx1, ry1, rx2, ry2 = reset_btn
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (20, 150, 65), -1)
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (70, 255, 150), 2)
        rt = "Reset Game"
        (rtw, rth), _ = cv2.getTextSize(rt, font_d, 0.75, 2)
        cv2.putText(overlay, rt, (rx1+(rx2-rx1-rtw)//2, ry1+(ry2-ry1+rth)//2),
                    font_d, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # Exit button (red)
        ex1, ey1, ex2, ey2 = exit_btn
        cv2.rectangle(overlay, (ex1, ey1), (ex2, ey2), (130, 25, 25), -1)
        cv2.rectangle(overlay, (ex1, ey1), (ex2, ey2), (255, 95, 95), 2)
        et = "Exit"
        (etw, eth), _ = cv2.getTextSize(et, font_d, 0.75, 2)
        cv2.putText(overlay, et, (ex1+(ex2-ex1-etw)//2, ey1+(ey2-ey1+eth)//2),
                    font_d, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # hint
        hint = "Press R = Reset    ESC = Exit"
        (htw, _), _ = cv2.getTextSize(hint, font_s, 0.48, 1)
        cv2.putText(overlay, hint, ((win_w - htw) // 2, cy + 200),
                    font_s, 0.48, (140, 140, 140), 1, cv2.LINE_AA)

        cv2.imshow(window_name, overlay)
        key = cv2.waitKey(30) & 0xFF
        if key == 27 or key == ord('q'):
            choice[0] = 'exit'
        elif key in (ord('r'), ord('R')):
            choice[0] = 'reset'

        frame_n += 1

    return choice[0]


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DISPLAY_W     = 1280
DISPLAY_H     = 720
PUZZLE_WIN    = "Puzzle"
LIVE_WIN      = "Live Puzzle"
GRID_SIZE     = 3
PINCH_FRAMES  = 45        # frames to hold pinch before capture


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # Warm up the detector before opening the camera window
    print("Loading hand detector …")
    _get_detector()
    print("Ready.")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    use_camera = cap.isOpened()
    if not use_camera:
        print("No camera found, using dummy frame for testing.")
        # Create a dummy frame
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(dummy_frame, "No Camera - Dummy Frame", (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.namedWindow(LIVE_WIN,  cv2.WINDOW_NORMAL)
    cv2.resizeWindow(LIVE_WIN, DISPLAY_W, DISPLAY_H)

    captured      = False
    puzzle_ui     = None
    puzzle_snap   = None
    pinch_counter = 0

    while True:
        if use_camera:
            ret = False
            for _ in range(5):  # Retry up to 5 times
                ret, raw = cap.read()
                if ret:
                    break
            if not ret:
                print("Camera read error – exiting.")
                break
        else:
            raw = dummy_frame.copy()
            ret = True

        # Square-crop the frame so puzzle pieces are square
        h, w   = raw.shape[:2]
        side   = min(h, w)
        y0     = (h - side) // 2
        x0     = (w - side) // 2
        square = raw[y0:y0+side, x0:x0+side]

        # ── CAPTURE MODE ─────────────────────────────────────────────────────
        if not captured:
            frame  = square.copy()
            GREEN  = (57, 255, 20)
            YELLOW = (30, 230, 255)
            font   = cv2.FONT_HERSHEY_SIMPLEX

            cv2.putText(frame,
                        "Show BOTH hands & PINCH to capture puzzle",
                        (8, 28), font, 0.55, GREEN, 2, cv2.LINE_AA)

            hands = detect_hands(frame)
            for lm in hands:
                draw_skeleton(frame, lm)

            rect_pts = None
            if len(hands) == 2:
                pts    = [hands[0][0], hands[0][17], hands[1][0], hands[1][17]]
                pts_np = np.array(pts, dtype=np.int32)
                xm, xM = pts_np[:, 0].min(), pts_np[:, 0].max()
                ym, yM = pts_np[:, 1].min(), pts_np[:, 1].max()
                rect_pts = (xm, ym, xM, yM)
                cv2.rectangle(frame, (xm, ym), (xM, yM), YELLOW, 2)
                cv2.putText(frame, "PINCH to capture",
                            (xm + 4, ym - 8), font, 0.55, YELLOW, 2, cv2.LINE_AA)

            pinching = any(is_pinching(lm) for lm in hands)

            if rect_pts and pinching:
                pinch_counter += 1
                cx_ = (rect_pts[0] + rect_pts[2]) // 2
                cy_ = (rect_pts[1] + rect_pts[3]) // 2
                ang = int(360 * pinch_counter / PINCH_FRAMES)
                cv2.ellipse(frame, (cx_, cy_), (38, 38), -90, 0, ang, GREEN, 4)
                secs = max(0.0, (PINCH_FRAMES - pinch_counter) / 30)
                cv2.putText(frame, f"{secs:.1f}s",
                            (cx_ - 22, cy_ + 9), font, 0.75, (255, 255, 255), 2)

                if pinch_counter >= PINCH_FRAMES:
                    xm, ym, xM, yM = rect_pts
                    xm, xM = max(0, xm), min(side, xM)
                    ym, yM = max(0, ym), min(side, yM)
                    if xM - xm > 20 and yM - ym > 20:
                        puzzle_snap = square[ym:yM, xm:xM].copy()
                        captured    = True
                        pinch_counter = 0

                        puzzle_ui = PuzzleUI(puzzle_snap, GRID_SIZE)
                        cv2.namedWindow(PUZZLE_WIN,  cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(PUZZLE_WIN, 800, 800)
                        cv2.setMouseCallback(PUZZLE_WIN, puzzle_ui.mouse_event)
                    else:
                        pinch_counter = 0
            else:
                pinch_counter = max(0, pinch_counter - 2)

            disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
            cv2.imshow(LIVE_WIN, disp)

        # ── PUZZLE MODE ───────────────────────────────────────────────────────
        else:
            solved = puzzle_ui.show(window_name=PUZZLE_WIN)

            if solved:
                # Brief flash
                flash = np.zeros((800, 800, 3), dtype=np.uint8)
                cv2.putText(flash, "COMPLETE!",
                            (145, 420), cv2.FONT_HERSHEY_DUPLEX,
                            2.4, (0, 255, 180), 5, cv2.LINE_AA)
                cv2.imshow(PUZZLE_WIN, flash)
                cv2.waitKey(900)

                action = show_congratulations(PUZZLE_WIN, 800, 800)

                if action == 'reset':
                    puzzle_ui = PuzzleUI(puzzle_snap, GRID_SIZE)
                    cv2.setMouseCallback(PUZZLE_WIN, puzzle_ui.mouse_event)
                else:          # 'exit'
                    break

        # ── Key handler ───────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == 27:   # ESC
            if captured:
                captured = False
                puzzle_ui = None
                cv2.destroyWindow(PUZZLE_WIN)
            else:
                break

    if use_camera:
        cap.release()
    _get_detector().close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

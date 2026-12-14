import argparse
import math  # NEW
import sys
from contextlib import ExitStack

import cv2

from core.gesture import Gesture
from core.hand_tracker import HandTracker
from ui.keyboard_ui import draw_keyboard, get_hovered_key, keyboard_positions
from utils.config import BG_COLOR


def main(camera_index=0):
    """Run the desktop application and return a process exit status."""
    try:
        with ExitStack() as resources:
            cap = cv2.VideoCapture(camera_index)
            resources.callback(cap.release)
            if not cap.isOpened():
                print(f"Cannot open camera {camera_index}. Check access and camera index.", file=sys.stderr)
                return 1

            from pynput.keyboard import Controller, Key  # CHANGED

            keyboard = Controller()
            hand_tracker = HandTracker()
            resources.callback(hand_tracker.close)
            resources.callback(cv2.destroyAllWindows)
            gesture = Gesture()
            locked_key = None  # NEW

            while True:
                ok, frame = cap.read()
                if not ok or frame is None or not frame.size:
                    print(f"Cannot read a frame from camera {camera_index}.", file=sys.stderr)
                    return 1

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                results = hand_tracker.process(frame)
                hovered = None
                hand = None

                if results.multi_hand_landmarks:
                    hand = results.multi_hand_landmarks[0]

                    def point(i):
                        lm = hand.landmark[i]
                        return (int(lm.x * width), int(lm.y * height))

                    thumb, index = point(4), point(8)
                    ratio = math.dist(thumb, index) / max(math.dist(point(0), point(9)), 1)

                    # Highlight always follows your finger
                    hovered = get_hovered_key(*index, keyboard_positions(frame.shape))

                    # Typing uses the key from just before the pinch
                    if ratio > 0.42:
                        locked_key = hovered

                    if gesture.detect_click(ratio) and locked_key:
                        special_keys = {"SPACE": " ", "BACK": Key.backspace}
                        keyboard.tap(special_keys.get(locked_key, locked_key.lower()))
                else:
                    locked_key = None
                    gesture.pinched = False

                frame[:] = BG_COLOR
                draw_keyboard(frame, hovered)
                if hand is not None:
                    hand_tracker.draw(frame, hand)
                cv2.imshow("AirKey Vision", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, cv2.error) as error:
        print(f"AirKey Vision could not continue: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AirKey Vision gesture-controlled virtual keyboard")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("--camera must be nonnegative")
    sys.exit(main(args.camera))
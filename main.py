import argparse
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

            from pynput.keyboard import Controller

            keyboard = Controller()
            hand_tracker = HandTracker()
            resources.callback(hand_tracker.close)
            resources.callback(cv2.destroyAllWindows)
            gesture = Gesture()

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
                    thumb, index = hand.landmark[4], hand.landmark[8]
                    thumb_xy = (int(thumb.x * width), int(thumb.y * height))
                    index_xy = (int(index.x * width), int(index.y * height))
                    hovered = get_hovered_key(*index_xy, keyboard_positions(frame.shape))
                    if gesture.detect_click(thumb_xy, index_xy) and hovered:
                        keyboard.tap(" " if hovered == "SPACE" else hovered.lower())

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

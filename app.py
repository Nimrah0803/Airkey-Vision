import html
import math

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from core.gesture import Gesture
from core.hand_tracker import HandTracker
from ui.keyboard_ui import draw_keyboard, get_hovered_key, keyboard_positions
from utils.config import BG_COLOR

st.set_page_config(page_title="AirKey Vision", page_icon="⌨️", layout="wide")

CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top left, #1e1b4b, #0b1020 55%);
    color: #e5e7eb;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.5rem; max-width: 1400px; }

.hero { text-align: center; margin-bottom: 1.5rem; }
.hero h1 {
    font-size: 3rem;
    font-weight: 800;
    margin: 0;
    padding: 0;
    background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { color: #94a3b8; margin: .3rem 0 0; }

.label { font-weight: 700; color: #c4b5fd; margin-bottom: .5rem; }

.notepad {
    min-height: 300px;
    max-height: 420px;
    overflow-y: auto;
    padding: 1.2rem;
    border-radius: 16px;
    border: 1px solid rgba(167, 139, 250, .4);
    background: rgba(255, 255, 255, .05);
    box-shadow: 0 0 30px rgba(124, 58, 237, .2);
    font: 1.6rem/1.5 ui-monospace, monospace;
    color: #f8fafc;
    white-space: pre-wrap;
    word-break: break-word;
}
.cursor { color: #22d3ee; animation: blink 1s step-end infinite; }
@keyframes blink { 50% { opacity: 0; } }
.count { text-align: right; color: #94a3b8; font-size: .85rem; margin: .4rem 0 .8rem; }

.stButton button, .stDownloadButton button {
    width: 100%;
    border: none;
    border-radius: 10px;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
    color: white;
}
.stButton button:hover, .stDownloadButton button:hover {
    filter: brightness(1.15);
    color: white;
}
video { border-radius: 16px; }
</style>
"""


class KeyboardProcessor(VideoProcessorBase):
    def __init__(self, typed):
        self.typed = typed
        self.tracker = HandTracker()
        self.gesture = Gesture()
        self.locked_key = None

    def press(self, key):
        if key == "BACK":
            self.typed["text"] = self.typed["text"][:-1]
        elif key == "SPACE":
            self.typed["text"] += " "
        else:
            self.typed["text"] += key.lower()

    def recv(self, video_frame):
        frame = cv2.flip(video_frame.to_ndarray(format="bgr24"), 1)
        height, width = frame.shape[:2]
        results = self.tracker.process(frame)
        hovered = None
        hand = None

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            def point(i):
                lm = hand.landmark[i]
                return (int(lm.x * width), int(lm.y * height))

            thumb, index = point(4), point(8)
            ratio = math.dist(thumb, index) / max(math.dist(point(0), point(9)), 1)
            hovered = get_hovered_key(*index, keyboard_positions(frame.shape))

            if ratio > 0.42:
                self.locked_key = hovered

            if self.gesture.detect_click(ratio) and self.locked_key:
                self.press(self.locked_key)
        else:
            self.locked_key = None
            self.gesture.pinched = False

        frame[:] = BG_COLOR
        draw_keyboard(frame, hovered)
        if hand is not None:
            self.tracker.draw(frame, hand)
        return av.VideoFrame.from_ndarray(frame, format="bgr24")

    def on_ended(self):
        self.tracker.close()


typed = st.session_state.setdefault("typed", {"text": ""})


def backspace():
    typed["text"] = typed["text"][:-1]


def add_space():
    typed["text"] += " "


def clear():
    typed["text"] = ""


@st.fragment(run_every=0.3)
def notepad():
    text = typed["text"]
    st.markdown('<div class="label">📝 Your text</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="notepad">{html.escape(text)}<span class="cursor">|</span></div>'
        f'<div class="count">{len(text.split())} words · {len(text)} characters</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.button("⌫ Back", on_click=backspace)
    c2.button("␣ Space", on_click=add_space)
    c3.button("🗑 Clear", on_click=clear)
    c4.download_button("⬇ Save", text, file_name="airkey.txt")


st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>AirKey Vision</h1>'
    "<p>Type in the air. Point at a key, then pinch.</p></div>",
    unsafe_allow_html=True,
)

keyboard_col, text_col = st.columns([3, 2], gap="large")

with keyboard_col:
    st.markdown('<div class="label">⌨️ Air keyboard</div>', unsafe_allow_html=True)
    webrtc_streamer(
        key="airkey",
        video_processor_factory=lambda: KeyboardProcessor(typed),
                media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 360},
                "frameRate": {"ideal": 24, "max": 30},
            },
            "audio": False,
        },
        async_processing=True,
    )

with text_col:
    notepad()
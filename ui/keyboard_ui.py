import cv2

from utils.config import (
    HOVER_COLOR,
    KEY_BORDER,
    KEY_COLOR,
    KEY_GAP,
    KEY_H,
    KEY_W,
    START_X,
    START_Y,
    TEXT_COLOR,
)

KEYS = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L","BACK"],
    ["Z","X","C","V","B","N","M","SPACE"]
]

def keyboard_scale(shape):
    height, width = shape[:2]
    keyboard_width = START_X + 11 * KEY_W + 10 * KEY_GAP
    keyboard_height = START_Y + 3 * KEY_H + 2 * KEY_GAP
    return min(1.0, (width - 2) / keyboard_width, (height - 2) / keyboard_height)


def keyboard_positions(shape):
    scale = max(0, keyboard_scale(shape))
    positions = []
    for row_index, row in enumerate(KEYS):
        for column, key in enumerate(row):
            x = START_X + column * (KEY_W + KEY_GAP)
            y = START_Y + row_index * (KEY_H + KEY_GAP)
            key_units = {"SPACE": 4, "BACK": 2}.get(key, 1)
            width = key_units * KEY_W + (key_units - 1) * KEY_GAP
            left, top = round(x * scale), round(y * scale)
            positions.append(
                (key, left, top, round((x + width) * scale) - left,
                 round((y + KEY_H) * scale) - top)
            )
    return positions


def draw_keyboard(frame, hover_key=None):
    positions = keyboard_positions(frame.shape)
    scale = keyboard_scale(frame.shape)
    if scale <= 0:
        return positions

    font_scale = 1.1 * scale
    stroke = max(1, round(2 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for key, x, y, width, height in positions:
        fill = HOVER_COLOR if key == hover_key else KEY_COLOR
        border = (255, 255, 255) if key == hover_key else KEY_BORDER
        end = (x + width, y + height)
        cv2.rectangle(frame, (x, y), end, fill, -1)
        cv2.rectangle(frame, (x, y), end, border, stroke)
        (text_width, text_height), _ = cv2.getTextSize(key, font, font_scale, stroke)
        origin = (x + (width - text_width) // 2, y + (height + text_height) // 2)
        cv2.putText(frame, key, origin, font, font_scale, TEXT_COLOR, stroke, cv2.LINE_AA)

    return positions


def get_hovered_key(x, y, keys):
    for key, kx, ky, kw, kh in keys:
        if kx < x < kx + kw and ky < y < ky + kh:
            return key
    return None

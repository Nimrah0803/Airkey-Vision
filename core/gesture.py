class Gesture:
    PRESS = 0.35    # pinch closer than this = click (raise if pinches are missed)
    RELEASE = 0.50  # open wider than this before the next click

    def __init__(self):
        self.pinched = False

    def detect_click(self, ratio):
        if not self.pinched and ratio < self.PRESS:
            self.pinched = True
            return True
        if ratio > self.RELEASE:
            self.pinched = False
        return False
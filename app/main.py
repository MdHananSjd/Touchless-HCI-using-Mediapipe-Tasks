import cv2
import pyautogui
import time
from pathlib import Path

from vision.hand_tracker import HandTracker
from utils.smoothing import ExponentialSmoother
from gestures.basic_gestures import GestureDetector
from utils.debounce import Cooldown

pyautogui.FAILSAFE = False

screen_w, screen_h = pyautogui.size()

smoother = ExponentialSmoother(alpha=0.7)
gestures = GestureDetector()
cooldown = Cooldown(delay=0.5)

cam = cv2.VideoCapture(0)

model_path = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
tracker = HandTracker(str(model_path))

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

# Scroll state
scrolling = False
prev_scroll_y = None
SCROLL_SENSITIVITY = 40

while True:
    ret, frame = cam.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = tracker.process(rgb)
    if result and result.hand_landmarks:
        lm = result.hand_landmarks[0]

        # ---------------------------
        # Scroll gesture detection
        # ---------------------------

        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y
        ring_down = lm[16].y > lm[14].y
        pinky_down = lm[20].y > lm[18].y

        scroll_mode = index_up and middle_up and ring_down and pinky_down

        if scroll_mode:
            current_y = lm[8].y

            if not scrolling:
                prev_scroll_y = current_y
                scrolling = True
            else:
                delta = prev_scroll_y - current_y
                scroll_value = int(delta * SCROLL_SENSITIVITY)
                pyautogui.scroll(scroll_value)
                prev_scroll_y = current_y

            cv2.putText(frame, "SCROLL MODE", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        else:
            scrolling = False
            prev_scroll_y = None

            # Cursor movement

            raw_x = lm[8].x * screen_w
            raw_y = lm[8].y * screen_h
            x, y = smoother.smooth(raw_x, raw_y)
            pyautogui.moveTo(x, y)

            # Pinch click

            is_pinch = gestures.pinch(lm)
            if is_pinch and cooldown.ready():
                pyautogui.click()


        # Draw skeleton
        for start, end in HAND_CONNECTIONS:
            x1, y1 = int(lm[start].x * frame.shape[1]), int(lm[start].y * frame.shape[0])
            x2, y2 = int(lm[end].x * frame.shape[1]), int(lm[end].y * frame.shape[0])
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        # Draw landmarks
        for point in lm:
            cx, cy = int(point.x * frame.shape[1]), int(point.y * frame.shape[0])
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

        # Pinch highlight
        if gestures.pinch(lm):
            thumb_tip = lm[4]
            index_tip = lm[8]
            x1, y1 = int(thumb_tip.x * frame.shape[1]), int(thumb_tip.y * frame.shape[0])
            x2, y2 = int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0])
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, "Pinch", (x2 + 10, y2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    cv2.imshow("Touchless Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

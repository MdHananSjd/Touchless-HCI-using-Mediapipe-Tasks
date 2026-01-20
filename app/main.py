import cv2
import pyautogui
from pathlib import Path
from vision.hand_tracker import HandTracker
from utils.smoothing import ExponentialSmoother
from gestures.basic_gestures import GestureDetector
from utils.debounce import Cooldown

screen_w, screen_h = pyautogui.size()

smoother = ExponentialSmoother(alpha=0.7)

gestures = GestureDetector()

cooldown = Cooldown(delay=0.5)

cam = cv2.VideoCapture(0)
model_path = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
tracker = HandTracker(str(model_path))

while True:
    ret, frame = cam.read()
    if not ret:
        continue

    # Mirror the frame
    frame = cv2.flip(frame, 1)

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run hand tracking
    result = tracker.process(rgb)
    if result and result.hand_landmarks:
        lm = result.hand_landmarks[0]

        # Cursor movement
        raw_x = lm[8].x * screen_w
        raw_y = lm[8].y * screen_h
        x, y = smoother.smooth(raw_x, raw_y)
        pyautogui.moveTo(x, y)

        # Pinch click
        if gestures.pinch(lm) and cooldown.ready():
            pyautogui.click()

    # Show webcam feed
    cv2.imshow("Touchless Control", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

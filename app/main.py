import cv2
from camera.webcam import Webcam
from vision.hand_tracker import HandTracker
from gestures.basic_gestures import GestureDetector
from controller.mouse import MouseController

cam = Webcam()
tracker = HandTracker("models/hand_landmarker.task")
gestures = GestureDetector()
mouse = MouseController()

while True:
    
    ret, frame = cam.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = tracker.process(rgb)
    

    if result and result.hand_landmarks:
        lm = result.hand_landmarks[0]

        if gestures.index_up(lm):
            h, w, _ = frame.shape
            x = int(lm[8].x * w)
            y = int(lm[8].y * h)
            mouse.move(x, y)

    cv2.imshow("Touchless Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

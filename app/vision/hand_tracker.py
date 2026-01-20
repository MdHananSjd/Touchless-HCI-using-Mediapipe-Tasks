from pathlib import Path
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandTracker:
    def __init__(self, model_path):
        self.result = None
        model_path = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"

        def callback(result, image, timestamp_ms):
            self.result = result

        base = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=callback
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.timestamp = 0

    def process(self, frame_rgb):
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )
        self.landmarker.detect_async(mp_image, self.timestamp)
        self.timestamp += 1
        return self.result

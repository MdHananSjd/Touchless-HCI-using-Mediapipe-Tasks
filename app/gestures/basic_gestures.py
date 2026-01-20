class GestureDetector:
    def __init__(self):
        pass

    def index_up(self, landmarks):
        return landmarks[8].y < landmarks[6].y

    def pinch(self, landmarks, threshold=0.03):
        dx = landmarks[4].x - landmarks[8].x
        dy = landmarks[4].y - landmarks[8].y
        return (dx*dx + dy*dy) ** 0.5 < threshold

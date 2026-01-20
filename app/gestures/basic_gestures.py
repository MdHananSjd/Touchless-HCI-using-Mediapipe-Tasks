class GestureDetector:
    def __init__(self):
        pass

    def index_up(self, landmarks):
        return landmarks[8].y < landmarks[6].y

    def pinch(self, landmarks, threshold=0.03):
        """
        landmarks: list of 21 landmarks
        threshold: normalized distance to detect pinch
        """
        dx = landmarks[4].x - landmarks[8].x
        dy = landmarks[4].y - landmarks[8].y
        distance = (dx**2 + dy**2)**0.5
        return distance < threshold

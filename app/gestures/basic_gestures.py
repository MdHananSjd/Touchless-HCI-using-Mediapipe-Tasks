class GestureDetector:
    def __init__(self):
        pass

    def index_up(self, landmarks):
        return landmarks[8].y < landmarks[6].y

    def pinch(self, landmarks, threshold=0.03):
        dx = landmarks[4].x - landmarks[8].x
        dy = landmarks[4].y - landmarks[8].y
        distance = (dx**2 + dy**2)**0.5
        return distance < threshold
    
    def tap(self, lm, threshold=0.04):
        dx = lm[8].x - lm[12].x
        dy = lm[8].y - lm[12].y
        return (dx * dx + dy * dy) ** 0.5 < threshold

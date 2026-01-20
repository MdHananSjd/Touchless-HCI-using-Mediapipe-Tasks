class ExponentialSmoother:
    def __init__(self, alpha=0.7):
        """
        alpha: 0 < alpha <= 1
        Higher alpha = more weight to current frame (more responsive)
        Lower alpha = more smoothing
        """
        self.alpha = alpha
        self.prev_x = None
        self.prev_y = None

    def smooth(self, x, y):
        if self.prev_x is None:
            self.prev_x, self.prev_y = x, y
            return x, y

        x_smooth = self.alpha * x + (1 - self.alpha) * self.prev_x
        y_smooth = self.alpha * y + (1 - self.alpha) * self.prev_y

        self.prev_x, self.prev_y = x_smooth, y_smooth
        return int(x_smooth), int(y_smooth)

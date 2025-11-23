import numpy as np
import collections
from scipy.spatial import distance

def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

def mouth_aspect_ratio(mouth):
    H = distance.euclidean(mouth[13], mouth[19])
    W = distance.euclidean(mouth[0], mouth[6])
    return H / W if W > 0 else 0

class PERCLOS:
    def __init__(self, window_seconds=60.0):
        self.window = window_seconds
        self.history = collections.deque()

    def update(self, eyes_closed):
        import time
        ts = time.time()
        self.history.append((ts, eyes_closed))
        while self.history and ts - self.history[0][0] > self.window:
            self.history.popleft()

    def value(self):
        if not self.history:
            return 0.0
        closed = sum(1 for _, c in self.history if c)
        return (closed / len(self.history)) * 100.0

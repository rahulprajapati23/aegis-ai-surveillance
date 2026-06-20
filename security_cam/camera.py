"""Threaded camera capture to eliminate OpenCV buffer lag."""

import cv2
import threading
import time

class ThreadedCamera:
    """Reads frames in a background thread and always returns the newest frame."""
    def __init__(self, src=0, width=1280, height=720):
        if str(src).isdigit():
            import sys
            if sys.platform.startswith("win"):
                self.stream = cv2.VideoCapture(int(src), cv2.CAP_DSHOW)
            else:
                self.stream = cv2.VideoCapture(int(src))
        else:
            self.stream = cv2.VideoCapture(src)
            
        if not self.stream.isOpened():
            raise RuntimeError("Could not open the webcam.")
            
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.grabbed, self.frame = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()
        
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            grabbed, frame = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
                
    def read(self):
        with self.lock:
            return self.grabbed, self.frame

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.stream.release()

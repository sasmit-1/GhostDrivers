import numpy as np
from collections import deque

class FrameStack:
    """
    Maintains a rolling window of the last N frames to provide the agent
    with temporal context (motion).
    """
    def __init__(self, keep: int = 4, frame_shape: tuple = (84, 84)):
        self.keep = keep
        self.frame_shape = frame_shape
        self.frames = deque(maxlen=keep)
        self.reset()

    def reset(self):
        """Clears the stack with zeroed frames."""
        self.frames.clear()
        zeros = np.zeros(self.frame_shape, dtype=np.uint8)
        for _ in range(self.keep):
            self.frames.append(zeros)

    def append(self, frame: np.ndarray):
        """Adds a new frame to the stack."""
        if frame.shape != self.frame_shape:
            raise ValueError(f"Expected frame shape {self.frame_shape}, got {frame.shape}")
        self.frames.append(frame)

    def get_stack(self) -> np.ndarray:
        """
        Returns the stack as a single numpy array of shape (keep, H, W).
        This shape matches PyTorch Conv2D channel-first expectation.
        """
        return np.stack(self.frames, axis=0)

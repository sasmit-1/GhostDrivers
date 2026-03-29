import cv2
import numpy as np

class FrameProcessor:
    """
    Processes raw screen captures into standardized tensors suitable for RL.
    Follows DeepMind's Atari pre-processing standard (Mnih et al., 2015).
    """
    def __init__(self, target_size=(84, 84)):
        self.target_size = target_size

    def process(self, frame: np.ndarray) -> np.ndarray:
        """
        Takes raw multi-channel capturing (typically BGRA from mss) and returns 
        an 84x84 Grayscale normalized array.
        """
        # Ensure it is at least 3 channels before cvtColor
        if frame.ndim == 3 and frame.shape[2] == 4:
            # mss provides BGRA by default
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        elif frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 2:
            gray = frame
        else:
            raise ValueError(f"Unexpected frame shape: {frame.shape}")

        # DeepMind Atari 2015 Pre-Processing standard size
        resized = cv2.resize(gray, self.target_size, interpolation=cv2.INTER_AREA)

        # SB3 CnnPolicy requires uint8 [0, 255] observations 
        return resized.astype(np.uint8)

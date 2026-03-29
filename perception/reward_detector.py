import cv2
import numpy as np
import logging
import os
import json

logger = logging.getLogger(__name__)


class RewardDetector:
    """
    Infers reward signal from raw screen pixels without any game API access.
    Uses a combination of strategies and picks the best one for the current game.

    Strategies (in order of reliability):
    1. OCR Score Detection — reads score digits directly  (slow, needs easyocr)
    2. Region Delta Detection — detects visual changes in score regions
    3. Game Over Detection — detects terminal state screens via template match
    4. Auto/Survival — simple +0.1 per step survived (fast, always works)
    """

    def __init__(self, strategy="auto", profile_path=None):
        self.strategy = strategy
        self.profile = self._load_profile(profile_path)
        self.last_score = 0
        self.last_frame = None
        self._step_counter = 0
        self.frozen_frames = 0

        # Only load OCR for the explicit OCR strategy — it's far too slow
        # for the "auto" fallback on a CPU laptop.
        self.ocr = None
        if strategy == "ocr":
            try:
                from perception.ocr_scorer import OCRScorer
                self.ocr = OCRScorer(use_gpu=False)
            except Exception as e:
                logger.warning(f"Could not initialise OCR scorer: {e}. Falling back to survival reward.")
                self.strategy = "auto"

        self.gameover_template = self._load_template(
            self.profile.get("gameover_template", "")
        )

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _load_profile(self, path) -> dict:
        if path and os.path.exists(path):
            with open(path, 'r') as f:
                return json.load(f)
        return {}

    def _load_template(self, path) -> np.ndarray:
        if path and os.path.exists(path):
            return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        return None

    def _crop_region(self, frame: np.ndarray, region: list) -> np.ndarray:
        """Crops a frame using relative coordinates [x1, y1, x2, y2]."""
        if not region or len(region) != 4:
            return frame
        h, w = frame.shape[:2]
        x1 = int(region[0] * w)
        y1 = int(region[1] * h)
        x2 = int(region[2] * w)
        y2 = int(region[3] * h)
        # Clamp to valid indices
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return frame
        return frame[y1:y2, x1:x2]

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        """Convert any frame (BGRA/BGR/Gray) to grayscale safely."""
        if frame.ndim == 2:
            return frame
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------ #
    #  Game-Over Detection                                                #
    # ------------------------------------------------------------------ #

    def _detect_gameover(self, frame: np.ndarray) -> bool:
        gray = self._to_gray(frame)

        # 1. Template matching explicit gameover screen if provided
        if self.gameover_template is not None:
            # Template needs to be smaller than the image
            if (gray.shape[0] >= self.gameover_template.shape[0] and
                    gray.shape[1] >= self.gameover_template.shape[1]):
                res = cv2.matchTemplate(gray, self.gameover_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > 0.8:
                    return True

        # 2. Motion-freeze fallback (for games like Dino)
        if self.last_frame is not None:
            last_gray = self._to_gray(self.last_frame)
            if last_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, last_gray)
                if np.mean(diff) < 0.5:
                    self.frozen_frames += 1
                else:
                    self.frozen_frames = 0
                    
                if self.frozen_frames > 5:
                    return True

        return False

    # ------------------------------------------------------------------ #
    #  Main API                                                           #
    # ------------------------------------------------------------------ #

    def detect_reward_and_done(self, frame: np.ndarray) -> tuple:
        """
        Takes the current raw game frame (BGRA from mss).
        Returns (reward: float, done: bool)
        """
        self._step_counter += 1
        done = self._detect_gameover(frame)

        if done:
            return -1.0, True  # clipped negative reward on death

        reward = 0.0
        score_region = self.profile.get("score_region", [])
        crop = self._crop_region(frame, score_region)

        if self.strategy == "ocr" and self.ocr:
            # Run OCR every 5th step to keep performance acceptable
            if self._step_counter % 5 == 0:
                current_score = self.ocr.extract_score(crop)
                if current_score > self.last_score:
                    reward = 1.0  # binary positive reward for score increase
                    self.last_score = current_score

        elif self.strategy == "delta":
            if self.last_frame is not None:
                last_crop = self._crop_region(self.last_frame, score_region)
                if last_crop.shape == crop.shape:
                    diff = cv2.absdiff(crop, last_crop)
                    diff_mean = np.mean(diff)
                    if diff_mean > 5.0:
                        reward = 1.0

        # For "auto" and any zero-reward step, give a small survival reward
        if reward == 0.0:
            reward = 0.1

        self.last_frame = frame.copy()
        return float(reward), done

    def reset(self):
        """Called at the start of an episode."""
        self.last_score = 0
        self.last_frame = None
        self._step_counter = 0
        self.frozen_frames = 0
        if self.ocr:
            self.ocr.reset()

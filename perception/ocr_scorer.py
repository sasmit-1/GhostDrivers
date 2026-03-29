import easyocr
import cv2
import numpy as np
import logging
import re

logger = logging.getLogger(__name__)

class OCRScorer:
    """
    Uses EasyOCR to read the score from a specific region of the screen.
    Designed to handle missing digits or misreads gracefully.
    """
    def __init__(self, use_gpu: bool = True):
        logger.info("Initializing EasyOCR (this may download weights on first run)...")
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)
        self.last_valid_score = 0
        self.last_raw_text = ""

    def reset(self):
        """Reset internal state, usually called at the beginning of an episode."""
        self.last_valid_score = 0
        self.last_raw_text = ""


    def _preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        Enhances the image for better OCR accuracy.
        Assumes img is a cropped portion of the raw screen capture.
        """
        # Convert to grayscale if not already
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        # Thresholding to get sharp black/white text
        # Using simple binary inverse thresholding (assuming dark text on light bg, or vice versa)
        # Otsu's method determines optimal threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        
        # Scaling up can help EasyOCR with very small text
        scale_factor = 2
        large = cv2.resize(thresh, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
        
        return large

    def extract_score(self, frame_crop: np.ndarray, confidence_threshold: float = 0.5) -> int:
        """
        Runs OCR on the provided image crop and attempts to parse it as an integer.
        Returns the new score if found, otherwise returns the last valid score.
        """
        processed = self._preprocess_for_ocr(frame_crop)
        
        # Read text
        results = self.reader.readtext(processed)
        
        if not results:
            return self.last_valid_score
            
        # Concatenate all detected text pieces that meet confidence
        full_text = ""
        for (bbox, text, prob) in results:
            if prob > confidence_threshold:
                full_text += text
                
        self.last_raw_text = full_text
                
        # Strip all non-numeric characters
        numeric_str = re.sub(r'\D', '', full_text)
        
        if numeric_str:
            try:
                score = int(numeric_str)
                # Sanity check: score shouldn't jump outrageously or go down maliciously
                if score < self.last_valid_score:
                    return self.last_valid_score
                
                if self.last_valid_score > 0 and (score - self.last_valid_score) > 1000:
                    return self.last_valid_score
                    
                self.last_valid_score = score
                return score
            except ValueError:
                pass
                
        return self.last_valid_score

"""
inference/ocr_reader.py
------------------------
Reads jersey numbers from cropped torso images using PaddleOCR.

Pre-processing pipeline applied before OCR:
  1. Grayscale conversion
  2. CLAHE contrast enhancement  (helps with dark jerseys on dark bg)
  3. Adaptive threshold           (optional, improves dark-on-light numbers)
  4. Back to BGR for PaddleOCR

Post-processing:
  - Keep only digits
  - Require 1–2 digit result (jersey numbers are 0–99)
  - Return confidence score alongside the number string
"""

from __future__ import annotations

import re

import cv2
import numpy as np

try:
    from paddleocr import PaddleOCR
    _PADDLE_AVAILABLE = True
except ImportError:
    _PADDLE_AVAILABLE = False


class JerseyOCR:
    """
    Parameters
    ----------
    use_preprocess : bool  Apply CLAHE + adaptive threshold before OCR.
    min_confidence : float Drop readings below this confidence (0–1).
    """

    def __init__(
        self,
        use_preprocess: bool = True,
        min_confidence: float = 0.5,
    ):
        if not _PADDLE_AVAILABLE:
            raise ImportError(
                "PaddleOCR is not installed.\n"
                "Run: pip install paddlepaddle paddleocr"
            )
        self.use_preprocess = use_preprocess
        self.min_confidence = min_confidence
        # angle_cls=True handles upside-down numbers (player facing away)
        self._ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            show_log=False,
            use_gpu=False,          # set True if CUDA available
        )

    def read_number(self, crop: np.ndarray) -> tuple[str | None, float]:
        """
        Parameters
        ----------
        crop : BGR numpy array of the jersey torso region

        Returns
        -------
        (number_string, confidence)  e.g. ("12", 0.91)
        (None, 0.0)                  if nothing usable detected
        """
        if crop is None or crop.size == 0:
            return None, 0.0

        img = self._preprocess(crop) if self.use_preprocess else crop

        try:
            result = self._ocr.ocr(img, cls=True)
        except Exception:
            return None, 0.0

        if not result or not result[0]:
            return None, 0.0

        best_number: str | None = None
        best_conf: float = 0.0

        for line in result[0]:
            if not line or len(line) < 2:
                continue
            text_block = line[1]
            if not text_block or len(text_block) < 2:
                continue
            text, conf = text_block[0], float(text_block[1])

            # Keep digits only; jersey numbers are 1–2 digits
            digits = re.sub(r"\D", "", text)
            if not digits or not (1 <= len(digits) <= 2):
                continue
            if conf < self.min_confidence:
                continue
            if conf > best_conf:
                best_number = digits
                best_conf   = conf

        return best_number, best_conf

    # ── Pre-processing ────────────────────────────────────────────────────────

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        Enhance contrast and binarise to make jersey numbers pop.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # CLAHE — adaptive histogram equalisation
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)

        # Adaptive threshold — makes white numbers on dark jersey crisp
        thresh = cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15, C=4,
        )

        # Convert back to BGR so PaddleOCR receives 3-channel image
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

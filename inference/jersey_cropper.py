"""
inference/jersey_cropper.py
----------------------------
Crops the torso region from a player bounding box.

Jersey numbers sit on the chest/abdomen — roughly the upper-middle
third of the bounding box for an upright player.  We skip the very top
(head) and bottom (legs) to reduce noise and improve OCR accuracy.

Crop window (tunable):
  top    : y1 + 15% of box height  (skip head)
  bottom : y1 + 55% of box height  (skip legs)
  left   : x1 + 5%  of box width   (trim edge noise)
  right  : x2 - 5%  of box width
"""

from __future__ import annotations

import cv2
import numpy as np


class JerseyCropper:
    """
    Extracts the jersey number region from a player bounding box.

    Parameters
    ----------
    top_frac    : float  Start of crop as fraction of box height (skip head).
    bottom_frac : float  End of crop as fraction of box height (skip legs).
    side_margin : float  Horizontal margin as fraction of box width.
    min_crop_px : int    Minimum crop area side length in pixels.
                         Crops smaller than this return None (too small for OCR).
    scale_factor: float  Upscale factor applied before returning.
                         PaddleOCR reads larger images more accurately.
    """

    def __init__(
        self,
        top_frac: float = 0.15,
        bottom_frac: float = 0.55,
        side_margin: float = 0.05,
        min_crop_px: int = 20,
        scale_factor: float = 2.5,
    ):
        self.top_frac    = top_frac
        self.bottom_frac = bottom_frac
        self.side_margin = side_margin
        self.min_crop_px = min_crop_px
        self.scale_factor = scale_factor

    def crop(self, frame: np.ndarray, bbox) -> np.ndarray | None:
        """
        Parameters
        ----------
        frame : H×W×3 BGR numpy array
        bbox  : (x1, y1, x2, y2) pixel coordinates

        Returns
        -------
        Upscaled BGR crop of the jersey region, or None if too small.
        """
        x1, y1, x2, y2 = map(int, bbox)

        bw = x2 - x1
        bh = y2 - y1
        if bw <= 0 or bh <= 0:
            return None

        # Compute crop window
        margin_x = int(bw * self.side_margin)
        crop_y1  = y1 + int(bh * self.top_frac)
        crop_y2  = y1 + int(bh * self.bottom_frac)
        crop_x1  = x1 + margin_x
        crop_x2  = x2 - margin_x

        # Clamp to frame bounds
        H, W = frame.shape[:2]
        crop_y1 = max(0, crop_y1)
        crop_y2 = min(H, crop_y2)
        crop_x1 = max(0, crop_x1)
        crop_x2 = min(W, crop_x2)

        if (crop_y2 - crop_y1) < self.min_crop_px or \
           (crop_x2 - crop_x1) < self.min_crop_px:
            return None

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

        # Upscale for better OCR accuracy
        if self.scale_factor != 1.0:
            new_w = int(crop.shape[1] * self.scale_factor)
            new_h = int(crop.shape[0] * self.scale_factor)
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        return crop

    def crop_debug(self, frame: np.ndarray, bbox) -> np.ndarray:
        """
        Returns the frame with the crop window drawn on it (for debugging).
        """
        x1, y1, x2, y2 = map(int, bbox)
        bw, bh = x2 - x1, y2 - y1
        margin_x = int(bw * self.side_margin)
        cy1 = y1 + int(bh * self.top_frac)
        cy2 = y1 + int(bh * self.bottom_frac)
        cx1 = x1 + margin_x
        cx2 = x2 - margin_x
        debug = frame.copy()
        cv2.rectangle(debug, (cx1, cy1), (cx2, cy2), (255, 140, 0), 2)
        return debug

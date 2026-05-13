"""
utils.py
────────
Helper functions shared across all watermarking algorithms.
"""

import cv2
import numpy as np


def resize_watermark(watermark: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Resize watermark to match the dimensions of the target image."""
    h, w = target.shape[:2]
    return cv2.resize(watermark, (w, h), interpolation=cv2.INTER_AREA)


def get_roi(image: np.ndarray, position: str, wm_h: int, wm_w: int):
    """
    Return the (y_start, x_start) offset so a watermark of size (wm_h, wm_w)
    is placed according to `position` on `image`.
    """
    h, w = image.shape[:2]
    padding = 10
    positions = {
        "Center":       ((h - wm_h) // 2,  (w - wm_w) // 2),
        "Top-Left":     (padding,           padding),
        "Top-Right":    (padding,           w - wm_w - padding),
        "Bottom-Left":  (h - wm_h - padding, padding),
        "Bottom-Right": (h - wm_h - padding, w - wm_w - padding),
        "Full":         (0,                 0),
    }
    return positions.get(position, positions["Center"])


def prepare_images(main_img: np.ndarray, wm_img: np.ndarray, position: str):
    """
    Prepare a canvas equal in size to main_img and place the watermark
    at the requested position.  Returns (canvas, y0, x0, wm_h, wm_w).
    For 'Full', the watermark is stretched to cover the whole image.
    """
    h, w = main_img.shape[:2]

    if position == "Full":
        wm_resized = cv2.resize(wm_img, (w, h), interpolation=cv2.INTER_AREA)
        return wm_resized, 0, 0, h, w

    # Keep watermark at its natural size (up to image size)
    wm_h = min(wm_img.shape[0], h)
    wm_w = min(wm_img.shape[1], w)
    wm_resized = cv2.resize(wm_img, (wm_w, wm_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros_like(main_img)
    y0, x0 = get_roi(main_img, position, wm_h, wm_w)

    # Guard against out-of-bounds
    y0 = max(0, min(y0, h - wm_h))
    x0 = max(0, min(x0, w - wm_w))

    canvas[y0:y0+wm_h, x0:x0+wm_w] = wm_resized[:wm_h, :wm_w]

    return canvas, y0, x0, wm_h, wm_w

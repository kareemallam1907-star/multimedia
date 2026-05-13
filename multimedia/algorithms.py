"""
algorithms.py
─────────────
All 8 watermarking algorithm functions.
Each function has the same signature:
    fn(main_img, wm_img, strength, position) -> np.ndarray

Algorithms:
  1. Transparency-based
  2. Additive
  3. Multiplicative
  4. LSB Matching
  5. LBP-based
  6. DCT (Discrete Cosine Transform)
  7. DWT (Discrete Wavelet Transform)
  8. HSI-based
"""

import cv2
import numpy as np
import pywt  # PyWavelets – pip install PyWavelets

from utils import prepare_images


# ── 1. Transparency-based ─────────────────────────────────────────────────────
def transparency_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                            alpha: float, position: str) -> np.ndarray:
    """
    Blend watermark over the main image using linear alpha compositing:
        result = (1 - alpha) * main + alpha * watermark
    alpha ∈ [0, 1] controls watermark visibility.
    """
    main_f = main_img.astype(np.float64)
    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)

    # Create alpha mask: non-zero watermark pixels are blended
    if wm_img.ndim == 3:
        gray_wm = cv2.cvtColor(wm_canvas.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        gray_wm = wm_canvas.astype(np.uint8)

    mask = (gray_wm > 0).astype(np.float64)
    if main_img.ndim == 3:
        mask = np.stack([mask] * 3, axis=-1)

    wm_f = wm_canvas.astype(np.float64)
    result = main_f * (1 - alpha * mask) + wm_f * (alpha * mask)
    return np.clip(result, 0, 255).astype(np.uint8)


# ── 2. Additive watermarking ─────────────────────────────────────────────────
def additive_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                       strength: float, position: str) -> np.ndarray:
    """
    Add a scaled watermark pattern directly to the host image:
        result = main + strength * watermark_normalized
    strength controls how much is added; result is clipped to [0, 255].
    """
    main_f = main_img.astype(np.float64)
    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)
    wm_norm = wm_canvas.astype(np.float64) / 255.0   # normalize to [0,1]
    result = main_f + strength * 255.0 * wm_norm
    return np.clip(result, 0, 255).astype(np.uint8)


# ── 3. Multiplicative watermarking ───────────────────────────────────────────
def multiplicative_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                              strength: float, position: str) -> np.ndarray:
    """
    Multiply the host image by a factor derived from the watermark:
        result = main * (1 + strength * watermark_normalized)
    More robust to JPEG compression than additive schemes.
    """
    main_f = main_img.astype(np.float64)
    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)
    wm_norm = wm_canvas.astype(np.float64) / 255.0
    result = main_f * (1.0 + strength * wm_norm)
    return np.clip(result, 0, 255).astype(np.uint8)


# ── 4. LSB Matching ───────────────────────────────────────────────────────────
def lsb_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                  strength: float, position: str) -> np.ndarray:
    """
    Least-Significant-Bit (LSB) steganographic watermarking.
    The number of LSBs replaced is derived from strength (1–4 bits).
    Hides data in the pixel LSBs; invisible at low bit-depths.
    """
    bits = max(1, min(4, int(strength * 4)))   # 1..4 bits
    main_copy = main_img.copy()
    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)

    # Quantise watermark into `bits`-level values
    divisor = 256 >> bits               # e.g. bits=1 → divisor=128
    wm_bits = (wm_canvas // divisor).astype(np.uint8)

    mask_clear = np.uint8((0xFF << bits) & 0xFF)  # clear lower `bits` of main
    main_clear = main_copy & mask_clear
    result = main_clear | (wm_bits & np.uint8(~mask_clear & 0xFF))
    return result.astype(np.uint8)


# ── 5. LBP-based watermarking ────────────────────────────────────────────────
def lbp_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                  strength: float, position: str) -> np.ndarray:
    """
    Local Binary Pattern (LBP) texture-aware watermarking.
    The watermark is modulated by the LBP texture map of the host image,
    so embedding strength adapts to local texture complexity.
    """
    if main_img.ndim == 3:
        gray = cv2.cvtColor(main_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = main_img.copy()

    # Compute simple LBP
    lbp = np.zeros_like(gray, dtype=np.uint8)
    for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
        shifted = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
        lbp += (gray >= shifted).astype(np.uint8)

    # Normalise LBP to [0,1] to use as a spatially-varying alpha
    lbp_norm = lbp.astype(np.float64) / lbp.max()
    if main_img.ndim == 3:
        lbp_norm = np.stack([lbp_norm] * 3, axis=-1)

    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)
    main_f = main_img.astype(np.float64)
    wm_f   = wm_canvas.astype(np.float64)

    result = main_f + strength * lbp_norm * wm_f
    return np.clip(result, 0, 255).astype(np.uint8)


# ── 6. DCT watermarking ───────────────────────────────────────────────────────
def dct_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                  strength: float, position: str) -> np.ndarray:
    """
    Discrete Cosine Transform (DCT) frequency-domain watermarking.
    The image is split into 8×8 blocks; the watermark pattern is embedded
    into the mid-frequency DCT coefficients of each block.
    Robust against standard image processing operations.
    """
    def embed_channel(channel: np.ndarray, wm_channel: np.ndarray) -> np.ndarray:
        h, w = channel.shape
        # Pad to multiple of 8
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        padded = np.pad(channel, ((0, ph), (0, pw)), mode='reflect').astype(np.float64)
        wm_rs  = cv2.resize(wm_channel, (padded.shape[1], padded.shape[0]),
                            interpolation=cv2.INTER_AREA).astype(np.float64)
        result = padded.copy()
        for i in range(0, padded.shape[0], 8):
            for j in range(0, padded.shape[1], 8):
                block     = padded[i:i+8, j:j+8]
                wm_block  = wm_rs[i:i+8, j:j+8]
                dct_block = cv2.dct(block)
                # Embed in mid-frequency band (rows/cols 3–5)
                dct_block[3:6, 3:6] += strength * 30.0 * (wm_block[3:6, 3:6] / 255.0)
                result[i:i+8, j:j+8] = cv2.idct(dct_block)
        return result[:h, :w]

    if main_img.ndim == 3:
        channels = cv2.split(main_img)
        wm_rs    = cv2.resize(wm_img, (main_img.shape[1], main_img.shape[0]),
                              interpolation=cv2.INTER_AREA)
        wm_chs   = cv2.split(wm_rs)
        result_chs = [embed_channel(c, w) for c, w in zip(channels, wm_chs)]
        result = cv2.merge(result_chs)
    else:
        wm_rs = cv2.resize(wm_img, (main_img.shape[1], main_img.shape[0]),
                           interpolation=cv2.INTER_AREA)
        if wm_rs.ndim == 3:
            wm_rs = cv2.cvtColor(wm_rs, cv2.COLOR_BGR2GRAY)
        result = embed_channel(main_img, wm_rs)

    return np.clip(result, 0, 255).astype(np.uint8)


# ── 7. DWT watermarking ───────────────────────────────────────────────────────
def dwt_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                  strength: float, position: str) -> np.ndarray:
    """
    Discrete Wavelet Transform (DWT) watermarking using the Haar wavelet.
    The watermark is embedded into the LL (approximation) sub-band, which
    is perceptually significant but relatively robust to noise.
    """
    def embed_channel(channel: np.ndarray, wm_channel: np.ndarray) -> np.ndarray:
        coeffs = pywt.dwt2(channel.astype(np.float64), 'haar')
        LL, (LH, HL, HH) = coeffs
        wm_rs = cv2.resize(wm_channel, (LL.shape[1], LL.shape[0]),
                           interpolation=cv2.INTER_AREA).astype(np.float64)
        LL_wm = LL + strength * 30.0 * (wm_rs / 255.0)
        rec   = pywt.idwt2((LL_wm, (LH, HL, HH)), 'haar')
        return rec[:channel.shape[0], :channel.shape[1]]

    if main_img.ndim == 3:
        channels = cv2.split(main_img)
        wm_rs    = cv2.resize(wm_img, (main_img.shape[1], main_img.shape[0]),
                              interpolation=cv2.INTER_AREA)
        wm_chs   = cv2.split(wm_rs)
        result_chs = [embed_channel(c, w) for c, w in zip(channels, wm_chs)]
        result = cv2.merge(result_chs)
    else:
        wm_rs = cv2.resize(wm_img, (main_img.shape[1], main_img.shape[0]),
                           interpolation=cv2.INTER_AREA)
        if wm_rs.ndim == 3:
            wm_rs = cv2.cvtColor(wm_rs, cv2.COLOR_BGR2GRAY)
        result = embed_channel(main_img, wm_rs)

    return np.clip(result, 0, 255).astype(np.uint8)


# ── 8. HSI-based watermarking ────────────────────────────────────────────────
def hsi_watermark(main_img: np.ndarray, wm_img: np.ndarray,
                  strength: float, position: str) -> np.ndarray:
    """
    HSI (Hue-Saturation-Intensity) colour-space watermarking.
    The image is converted to HSV; the watermark is embedded only in the
    Intensity (Value) channel, leaving colour (Hue/Saturation) intact.
    This minimises visible colour distortion.
    """
    if main_img.ndim != 3:
        return additive_watermark(main_img, wm_img, strength, position)

    hsv   = cv2.cvtColor(main_img, cv2.COLOR_BGR2HSV).astype(np.float64)
    h_ch, s_ch, v_ch = cv2.split(hsv)

    wm_canvas, _, _, _, _ = prepare_images(main_img, wm_img, position)
    wm_gray = cv2.cvtColor(wm_canvas, cv2.COLOR_BGR2GRAY).astype(np.float64)

    v_wm = v_ch + strength * (wm_gray / 255.0) * 60.0
    v_wm = np.clip(v_wm, 0, 255)

    hsv_wm = cv2.merge([h_ch, s_ch, v_wm]).astype(np.uint8)
    return cv2.cvtColor(hsv_wm, cv2.COLOR_HSV2BGR)


# ─────────────────────────────────────────────────────────────────────────────
#  REGISTRY – add new algorithms here
# ─────────────────────────────────────────────────────────────────────────────

ALGORITHMS = {
    "Transparency-based":   transparency_watermark,
    "Additive":             additive_watermark,
    "Multiplicative":       multiplicative_watermark,
    "LSB Matching":         lsb_watermark,
    "LBP-based":            lbp_watermark,
    "DCT":                  dct_watermark,
    "DWT":                  dwt_watermark,
    "HSI-based":            hsi_watermark,
}

ALGO_INFO = {
    "Transparency-based":  "Alpha blending: result = (1-α)·main + α·wm",
    "Additive":            "result = main + strength · wm",
    "Multiplicative":      "result = main · (1 + strength · wm)",
    "LSB Matching":        "Hides watermark in pixel LSBs (steganographic)",
    "LBP-based":           "Strength adapts to local texture via LBP map",
    "DCT":                 "Embeds in mid-freq DCT coefficients (8×8 blocks)",
    "DWT":                 "Embeds in Haar LL sub-band (wavelet domain)",
    "HSI-based":           "Embeds only in Intensity channel (keeps colour)",
}

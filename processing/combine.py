"""Arithmetic with two or more images (Labs 6 and 7)."""
import cv2
import numpy as np

from .common import clip8, luminance, same_size, to_rgb
from .transform import translate


def blend(img, other, alpha=50):
    """alpha * this image + (1 - alpha) * other image"""
    a = alpha / 100
    return clip8(a * img.astype(np.float32) + (1 - a) * same_size(img, other))


def add(img, other, mode="Clip at 255"):
    s = img.astype(np.float32) + same_size(img, other)
    return clip8(s if mode.startswith("Clip") else s * 255 / max(float(s.max()), 1))


def subtract(img, other, mode="Absolute |A - B|"):
    d = img.astype(np.float32) - same_size(img, other)
    return clip8({"A - B": d, "B - A": -d}.get(mode, np.abs(d)))


def change_mask(img, other, threshold=30):
    d = np.abs(img.astype(np.int16) - same_size(img, other).astype(np.int16)).max(2)
    return d > threshold


def detect_changes(img, other, threshold=30):
    """Dim everything and paint changed pixels red."""
    m = change_mask(img, other, threshold)
    out = to_rgb(luminance(img) * 0.6)
    out[m] = (255, 60, 60)
    return out


def multiply_mask(img, other):
    return clip8(img * (luminance(same_size(img, other)) / 255)[..., None])


def find_shift(reference, moved):
    """Phase correlation: how far (dx, dy) must `moved` go to line up with `reference`?"""
    a, b = luminance(reference), luminance(moved)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    cross = fa * np.conj(fb)
    peak = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), s=a.shape)
    y, x = np.unravel_index(int(peak.argmax()), peak.shape)
    h, w = a.shape
    return (int(x - w if x > w // 2 else x), int(y - h if y > h // 2 else y))


def average(img, others, align=True):
    """Average K shots of one scene. Random noise falls by sqrt(K)."""
    total = img.astype(np.float64)
    count = np.ones(img.shape[:2] + (1,))
    for o in others:
        o = same_size(img, o)
        dx, dy = find_shift(img, o) if align else (0, 0)
        if abs(dx) > img.shape[1] // 4 or abs(dy) > img.shape[0] // 4:
            dx = dy = 0                      # an unbelievable shift: do not trust it
        total += translate(o, dx, dy)
        count += translate(np.ones_like(o), dx, dy)[..., :1]
    return clip8(total / count)


def text_mask(shape, text):
    """White text tiled across a black image."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    size = max(0.5, w / 600)
    thick = max(1, round(size * 2))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    for i, y in enumerate(range(th + 10, h + th, th * 4)):
        for x in range(-(i % 2) * tw // 2, w, tw + 2 * th):
            cv2.putText(m, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, 255, thick)
    return m


def watermark(img, text="PixelMedic", alpha=30):
    """Watermarked = Host + alpha * Watermark"""
    m = text_mask(img.shape, text or " ")[..., None] / 255
    return clip8(img.astype(np.float32) + alpha * m)


def extract_watermark(img, other, threshold=5):
    """Extracted = Watermarked - Host, then threshold."""
    d = (img.astype(np.int16) - same_size(img, other)).max(2)
    return to_rgb((d > threshold) * 255)

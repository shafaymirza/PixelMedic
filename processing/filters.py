"""Convolution, sharpening and edge detection (Lab 10). Written from scratch."""
import numpy as np

from .common import clip8, luminance, to_rgb

ROBERTS_X = np.array([[1, 0], [0, -1]], np.float32)
ROBERTS_Y = np.array([[0, 1], [-1, 0]], np.float32)
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y = SOBEL_X.T
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
PREWITT_Y = PREWITT_X.T
LAPLACIAN_4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
LAPLACIAN_8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32)
# These are named after the LINE each mask detects.
LINE_MASKS = {
    "Horizontal": np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]], np.float32),
    "Vertical": np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]], np.float32),
    "Diagonal \\": np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]], np.float32),
    "Diagonal /": np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]], np.float32),
}


def convolve(img, kernel):
    """2-D convolution with mirrored borders. Returns float32.

    Rather than visiting each pixel in a slow Python loop, we shift the whole
    image once per kernel value, multiply, and add. The answer is identical.
    """
    k = np.asarray(kernel, np.float32)[::-1, ::-1]      # convolution flips the kernel
    kh, kw = k.shape
    a = img.astype(np.float32)
    h, w = a.shape[:2]
    top, left = (kh - 1) // 2, (kw - 1) // 2
    pad = [(top, kh - 1 - top), (left, kw - 1 - left)] + [(0, 0)] * (a.ndim - 2)
    p = np.pad(a, pad, mode="symmetric")
    out = np.zeros_like(a)
    for i in range(kh):
        for j in range(kw):
            if k[i, j]:
                out += k[i, j] * p[i:i + h, j:j + w]
    return out


def gaussian_1d(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-x**2 / (2 * sigma**2))
    return (g / g.sum()).astype(np.float32)


def gaussian_blur_f(img, sigma):
    """Gaussian blur as float. Separable: one row pass and one column pass."""
    g = gaussian_1d(sigma)
    return convolve(convolve(img, g[None, :]), g[:, None])


def gaussian_blur(img, sigma=2.0):
    return clip8(gaussian_blur_f(img, sigma))


_EDGE = {"Roberts": (ROBERTS_X, ROBERTS_Y), "Sobel": (SOBEL_X, SOBEL_Y),
         "Prewitt": (PREWITT_X, PREWITT_Y)}


def gradient_edges(img, operator="Sobel", threshold=0):
    """Magnitude sqrt(Gx^2 + Gy^2), scaled so the strongest edge is white."""
    kx, ky = _EDGE[operator]
    y = luminance(img)
    mag = np.hypot(convolve(y, kx), convolve(y, ky))
    mag *= 255 / max(float(mag.max()), 1e-6)
    if threshold:
        mag = np.where(mag >= threshold, 255, 0)
    return to_rgb(mag)


def laplacian_edges(img, neighbours="4 neighbours"):
    k = LAPLACIAN_4 if neighbours.startswith("4") else LAPLACIAN_8
    r = np.abs(convolve(luminance(img), k))
    return to_rgb(r * 255 / max(float(r.max()), 1e-6))


def line_detect(img, direction="Horizontal"):
    r = np.maximum(convolve(luminance(img), LINE_MASKS[direction]), 0)
    return to_rgb(r * 255 / max(float(r.max()), 1e-6))


def log_edges(img, sigma=1.5, output="Response"):
    """Laplacian of Gaussian: smooth first, because the Laplacian amplifies noise."""
    r = convolve(gaussian_blur_f(luminance(img), sigma), LAPLACIAN_4)
    if output == "Response":
        r = np.abs(r)
        return to_rgb(r * 255 / max(float(r.max()), 1e-6))
    # zero crossings: the sign changes and the jump is big enough to matter
    t = 0.75 * float(np.abs(r).mean())
    z = np.zeros(r.shape, bool)
    z[:, :-1] |= (r[:, :-1] * r[:, 1:] < 0) & (np.abs(r[:, :-1] - r[:, 1:]) > t)
    z[:-1] |= (r[:-1] * r[1:] < 0) & (np.abs(r[:-1] - r[1:]) > t)
    return to_rgb(z * 255)


def laplacian_sharpen(img, strength=1.0):
    """g = f - k * Laplacian(f)"""
    return clip8(img - strength * convolve(img, LAPLACIAN_4))


def unsharp(img, sigma=1.5, amount=1.0):
    """g = f + k * (f - blurred)"""
    f = img.astype(np.float32)
    return clip8(f + amount * (f - gaussian_blur_f(f, sigma)))


def high_boost(img, sigma=1.5, boost=1.7):
    """g = f + (A)(f - blurred): unsharp masking with A > 1."""
    return unsharp(img, sigma, boost)

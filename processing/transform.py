"""Geometric transformations (Lab 5). Interpolation is written from scratch.

All of these use INVERSE mapping: for every output pixel we ask "which input
position does this come from?", so the output never has holes.
"""
import numpy as np

from .common import clip8

METHODS = ["Nearest neighbour", "Bilinear", "Bicubic"]


def _cubic(t, a=-0.5):
    """Cubic convolution kernel: the weight of a pixel at distance t."""
    t = np.abs(t)
    return np.where(t <= 1, (a + 2) * t**3 - (a + 3) * t**2 + 1,
                    np.where(t < 2, a * t**3 - 5 * a * t**2 + 8 * a * t - 4 * a, 0))


def _taps(pos, method):
    """Neighbours of a fractional position: list of (integer index, weight)."""
    if method == "Nearest neighbour":
        return [(np.floor(pos + 0.5).astype(np.int64), None)]
    base = np.floor(pos).astype(np.int64)
    frac = (pos - base).astype(np.float32)
    if method == "Bilinear":
        return [(base, 1 - frac), (base + 1, frac)]
    return [(base + k, _cubic(frac - k).astype(np.float32)) for k in (-1, 0, 1, 2)]


def _resample_axis(a, new_len, axis, method):
    old = a.shape[axis]
    # pixel centres are lined up, so the picture does not shift by half a pixel
    pos = (np.arange(new_len) + 0.5) * old / new_len - 0.5
    shape = [1] * a.ndim
    shape[axis] = new_len
    out = 0
    for idx, w in _taps(pos, method):
        part = np.take(a, np.clip(idx, 0, old - 1), axis=axis)
        if w is None:
            return part
        out = out + part * w.reshape(shape)
    return out


def resize_to(img, height, width, method="Bilinear"):
    """Resize any (H, W[, C]) array; returns float32."""
    a = img.astype(np.float32)
    return _resample_axis(_resample_axis(a, height, 0, method), width, 1, method)


def resize(img, scale_x=100, scale_y=100, method="Bilinear"):
    h = max(1, round(img.shape[0] * scale_y / 100))
    w = max(1, round(img.shape[1] * scale_x / 100))
    if h * w > 25_000_000:
        raise ValueError("The resized image would be larger than 25 megapixels.")
    return clip8(resize_to(img, h, w, method))


def warp_affine(img, inverse, out_shape=None, method="Bilinear", fill=0):
    """Apply an affine transform. `inverse` (2x3) maps output (x, y) to input (x, y)."""
    h, w = img.shape[:2]
    oh, ow = out_shape or (h, w)
    y, x = np.mgrid[0:oh, 0:ow].astype(np.float32)
    m = np.asarray(inverse, np.float32)
    sx = m[0, 0] * x + m[0, 1] * y + m[0, 2]
    sy = m[1, 0] * x + m[1, 1] * y + m[1, 2]
    inside = (sx > -0.501) & (sx < w - 0.499) & (sy > -0.501) & (sy < h - 0.499)
    src = img.astype(np.float32)
    out = np.zeros((oh, ow, img.shape[2]), np.float32)
    for iy, wy in _taps(sy, method):
        iy = np.clip(iy, 0, h - 1)
        for ix, wx in _taps(sx, method):
            part = src[iy, np.clip(ix, 0, w - 1)]
            out += part if wx is None else part * (wx * wy)[..., None]
    out[~inside] = fill
    return clip8(out)


def rotate(img, angle=0.0, method="Bilinear", expand=True):
    """Counter-clockwise rotation about the centre."""
    if angle % 360 == 0:
        return img.copy()
    if angle % 90 == 0 and expand:
        return np.rot90(img, int(angle // 90)).copy()
    h, w = img.shape[:2]
    t = np.deg2rad(angle)
    c, s = np.cos(t), np.sin(t)
    ow, oh = w, h
    if expand:
        ow = int(np.ceil(abs(w * c) + abs(h * s)))
        oh = int(np.ceil(abs(w * s) + abs(h * c)))
    cx, cy, ox, oy = (w - 1) / 2, (h - 1) / 2, (ow - 1) / 2, (oh - 1) / 2
    inv = [[c, -s, cx - c * ox + s * oy], [s, c, cy - s * ox - c * oy]]
    return warp_affine(img, inv, (oh, ow), method)


def shear(img, shear_x=0.0, shear_y=0.0, method="Bilinear"):
    """x' = x + shx*y,  y' = shy*x + y. The canvas grows so nothing is cut off."""
    det = 1 - shear_x * shear_y
    if abs(det) < 0.05:
        raise ValueError("This shear would flatten the image. Reduce one of the sliders.")
    h, w = img.shape[:2]
    f = np.array([[1, shear_x], [shear_y, 1]])
    corners = f @ np.array([[0, w - 1, 0, w - 1], [0, 0, h - 1, h - 1]])
    lo, hi = corners.min(1), corners.max(1)
    ow, oh = (np.ceil(hi - lo) + 1).astype(int)
    inv = np.linalg.inv(f)
    return warp_affine(img, np.column_stack([inv, inv @ lo]), (oh, ow), method)


def translate(img, dx=0, dy=0):
    """Move right by dx and down by dy; uncovered pixels become black."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    if abs(dx) < w and abs(dy) < h:
        out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = \
            img[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def flip(img, direction="Horizontal"):
    if direction == "Horizontal":
        return img[:, ::-1].copy()
    if direction == "Vertical":
        return img[::-1].copy()
    return img[::-1, ::-1].copy()


def crop(img, left=0, top=0, right=0, bottom=0):
    """Remove a percentage from each side."""
    h, w = img.shape[:2]
    y0, y1 = round(h * top / 100), h - round(h * bottom / 100)
    x0, x1 = round(w * left / 100), w - round(w * right / 100)
    if y1 - y0 < 8 or x1 - x0 < 8:
        raise ValueError("The crop would leave almost nothing. Reduce the sliders.")
    return img[y0:y1, x0:x1].copy()

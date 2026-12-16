"""Small helpers shared by every processing module.

Convention used in the whole project: an image is an RGB uint8 NumPy array
of shape (height, width, 3).
"""
import cv2
import numpy as np


def clip8(a):
    """Round, clip to 0..255 and convert to 8-bit (avoids uint8 wrap-around)."""
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def luminance(img):
    """Y = 0.299 R + 0.587 G + 0.114 B  (Lab 4, Task 4). Returns float32 (H, W)."""
    f = img.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def gray8(img):
    return clip8(luminance(img))


def to_rgb(gray):
    """Copy one gray channel into R, G and B."""
    return np.repeat(clip8(gray)[..., None], 3, axis=2)


def replace_luminance(img, new_y):
    """Change brightness only: shift R, G and B by the change in luminance."""
    delta = np.asarray(new_y, np.float32) - luminance(img)
    return clip8(img.astype(np.float32) + delta[..., None])


def load_image(path):
    """Read an image as RGB. np.fromfile is used so non-English paths work."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ValueError(f"This file is not a readable image:\n{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(path, img):
    path = str(path)
    ext = "." + path.rsplit(".", 1)[-1].lower()
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError(f"Could not save as {ext}")
    buf.tofile(path)


def same_size(img, other):
    """Resize `other` to the size of `img` when they differ."""
    if other.shape[:2] == img.shape[:2]:
        return other
    return cv2.resize(other, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)

"""Noise models and noise-removal filters (Lab 11)."""
import cv2
import numpy as np

from .common import clip8

NOISES = ["Gaussian", "Salt & pepper", "Uniform", "Rayleigh", "Gamma (Erlang)", "Exponential"]


def add_noise(img, kind="Gaussian", level=20, seed=0, per_channel=True):
    """`level` is the noise standard deviation; for salt & pepper it is percent of pixels."""
    rng = np.random.default_rng(seed)
    shape = img.shape if per_channel else img.shape[:2] + (1,)
    if kind == "Salt & pepper":
        out = img.copy()
        r = rng.random(img.shape[:2])
        out[r < level / 200] = 0
        out[r > 1 - level / 200] = 255
        return out
    s = float(level)
    n = {"Gaussian": lambda: rng.normal(0, s, shape),
         "Uniform": lambda: rng.uniform(-s * 3**.5, s * 3**.5, shape),
         "Rayleigh": lambda: rng.rayleigh(s / (2 - np.pi / 2)**.5, shape),
         "Gamma (Erlang)": lambda: rng.gamma(2, s / 2**.5, shape),
         "Exponential": lambda: rng.exponential(max(s, 1e-6), shape)}[kind]()
    return clip8(img.astype(np.float32) + n)


def box_mean(a, k):
    """Local mean with an integral image: the cost does not depend on k."""
    a = a.astype(np.float64)
    r = k // 2
    p = np.pad(a, [(r + 1, r), (r + 1, r)] + [(0, 0)] * (a.ndim - 2), mode="symmetric")
    p[0], p[:, 0] = 0, 0
    s = p.cumsum(0).cumsum(1)
    return (s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]) / (k * k)


def arithmetic_mean(img, k=3):
    return clip8(box_mean(img, k))


def geometric_mean(img, k=3):
    return clip8(np.exp(box_mean(np.log(img.astype(np.float64) + 1), k)) - 1)


def harmonic_mean(img, k=3):
    return clip8(1 / box_mean(1 / (img.astype(np.float64) + 1), k) - 1)


def contra_harmonic(img, k=3, q=1.5):
    f = img.astype(np.float64) + 1          # +1 so a negative Q never divides by zero
    return clip8(box_mean(f**(q + 1), k) / box_mean(f**q, k) - 1)


def median(img, k=3):
    return cv2.medianBlur(img, int(k))


def ordered_windows(img, k, trim):
    """Sort each k x k window and average what is left after removing `trim`
    values from each end. Maximum trim is the median, so this also shows how a
    median filter works. Works in strips of rows to keep memory low."""
    r = k // 2
    p = np.pad(img, ((r, r), (r, r), (0, 0)), mode="symmetric")
    out = np.empty(img.shape, np.float32)
    for y in range(0, img.shape[0], 48):
        rows = min(48, img.shape[0] - y)
        win = np.lib.stride_tricks.sliding_window_view(p[y:y + rows + 2 * r], (k, k), axis=(0, 1))
        s = np.sort(win.reshape(*win.shape[:3], k * k), axis=-1)
        out[y:y + rows] = s[..., trim:k * k - trim].mean(-1)
    return out


def alpha_trimmed(img, k=5, percent=40):
    """Throw away the darkest and brightest `percent` (in total), average the rest."""
    return clip8(ordered_windows(img, k, min(int(k * k * percent / 200), (k * k - 1) // 2)))


def adaptive_wiener(img, k=5, sigma=20):
    """Adaptive local filter: g = f - (noise variance / local variance)(f - local mean).
    Flat area: the ratio is near 1, so average. Edge: the ratio is near 0, so keep."""
    f = img.astype(np.float64)
    m = box_mean(f, k)
    var = np.maximum(box_mean(f * f, k) - m * m, 1e-6)
    return clip8(f - np.minimum(sigma**2 / var, 1) * (f - m))


def impulse_mask(img, diff=40):
    """Pixels that are pure black or white AND very unlike their neighbours' median."""
    med = cv2.medianBlur(img, 5).astype(np.int16)
    extreme = np.all(img <= 1, axis=2) | np.all(img >= 254, axis=2)
    return extreme & (np.abs(img.astype(np.int16) - med).mean(2) > diff)


def adaptive_median(img, max_size=7):
    """Replace only impulse pixels, growing the window until the median is clean."""
    out = img.copy()
    todo = impulse_mask(img)
    for k in range(3, int(max_size) + 1, 2):
        if not todo.any():
            break
        med = cv2.medianBlur(img, k)
        good = todo & ~(np.all(med <= 1, axis=2) | np.all(med >= 254, axis=2))
        out[good] = med[good]
        todo &= ~good
    out[todo] = cv2.medianBlur(img, int(max_size))[todo]
    return out

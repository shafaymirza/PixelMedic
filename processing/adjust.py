"""Brightness, contrast, histograms and lighting (Labs 4, 6, 8 and 9)."""
import cv2
import numpy as np

from .common import clip8, gray8, luminance, replace_luminance, to_rgb
from .filters import gaussian_blur_f


def histogram(channel):
    return np.bincount(channel.ravel(), minlength=256)


def grayscale(img):
    return to_rgb(luminance(img))


def negative(img):
    return 255 - img


def brightness_contrast(img, brightness=0, contrast=0):
    return clip8((img.astype(np.float32) - 128) * (1 + contrast / 100) + 128 + brightness)


def saturation(img, amount=100):
    y = luminance(img)[..., None]
    return clip8(y + (img - y) * amount / 100)


def gamma(img, g=1.0):
    """s = 255 (r/255)^gamma. Gamma below 1 brightens, above 1 darkens."""
    return clip8(255 * (np.arange(256) / 255) ** g)[img]


def equalize_table(gray):
    """Lookup table s = 255 (CDF(r) - CDFmin) / (N - CDFmin)."""
    cdf = histogram(gray).cumsum()
    first = cdf[cdf > 0][0]
    if cdf[-1] == first:                     # a single flat colour
        return np.arange(256, dtype=np.uint8)
    return clip8((cdf - first) / (cdf[-1] - first) * 255)


def equalize(img):
    g = gray8(img)
    return replace_luminance(img, equalize_table(g)[g])


def clahe(img, clip=2.0, tiles=8):
    """Equalisation on small tiles, with a limit so noise is not over-amplified."""
    g = gray8(img)
    return replace_luminance(img, cv2.createCLAHE(clip, (int(tiles), int(tiles))).apply(g))


def stretch(img, low=1, high=99):
    """Contrast stretching between two percentiles."""
    y = luminance(img)
    a, b = np.percentile(y, [low, high])
    if b - a < 1:
        return img.copy()
    return clip8((img.astype(np.float32) - a) * 255 / (b - a))


def slow_blur(a, sigma):
    """A very wide blur. Done on a small copy, because nothing fine survives it."""
    h, w = a.shape[:2]
    f = max(1, int(sigma / 8))
    small = cv2.resize(a.astype(np.float32), (max(1, w // f), max(1, h // f)),
                       interpolation=cv2.INTER_AREA)
    blur = gaussian_blur_f(small, sigma / f)
    return cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)


def illumination(img, sigma=50):
    """Flat-field correction: divide by the estimated background light."""
    y = luminance(img)
    bg = np.maximum(slow_blur(y, sigma), 1)
    gain = np.percentile(bg, 95) / bg
    return clip8(img * gain[..., None])


def hdr(img, strength=60, tone=3.0):
    """Simulated HDR from three exposures, blended by how well exposed each pixel is."""
    f = img.astype(np.float32) / 255
    num = den = 0
    for k in (0.5, 1.0, 2.0):
        e = np.clip(f * k, 0, 1)
        y = e @ np.array([0.299, 0.587, 0.114], np.float32)
        w = (np.exp(-(y - 0.5) ** 2 / (2 * 0.2**2)) + 1e-3)[..., None]
        num, den = num + w * e, den + w
    fused = num / den
    fused = np.log1p(tone * fused) / np.log1p(tone)                # tone mapping
    detail = fused - slow_blur(fused, 12)
    out = np.clip(fused + 0.8 * detail, 0, 1)
    return clip8(255 * (f + (out - f) * strength / 100))


def shade(img, pattern="Radial (vignette)", strength=70):
    """Multiply by a mask with values between 0 and 1."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:1:h * 1j, 0:1:w * 1j]
    m = {"Horizontal": x, "Vertical": y,
         "Radial (vignette)": 1 - np.hypot(x - .5, y - .5) / .7072,
         "Stripes": 0.5 + 0.5 * np.sin(x * 40)}[pattern]
    return clip8(img * (1 - strength / 100 * (1 - m))[..., None])


def quantize(img, bits=3):
    """Keep L = 2^bits levels per channel."""
    levels = 2 ** int(bits)
    return clip8(np.floor(img.astype(np.float32) * levels / 256) * 255 / (levels - 1))


def pixelate(img, factor=8):
    """Fewer spatial samples: keep one sample per block, then enlarge again."""
    h, w = img.shape[:2]
    yy = np.minimum(np.arange(h) // factor * factor + factor // 2, h - 1)
    xx = np.minimum(np.arange(w) // factor * factor + factor // 2, w - 1)
    return img[yy][:, xx]

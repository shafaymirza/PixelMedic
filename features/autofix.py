"""AUTO-FIX: measure what is wrong with a photo, repair it, and say why."""
from dataclasses import dataclass

import cv2
import numpy as np

from processing import adjust, filters, noise
from processing.common import clip8, luminance


@dataclass
class Finding:
    problem: str
    evidence: str
    action: str
    reason: str


# (skewness, excess kurtosis) that theory predicts for each noise type
SHAPES = {"Gaussian": (0.0, 0.0), "Uniform": (0.0, -1.2), "Rayleigh": (0.63, 0.25),
          "Gamma (Erlang)": (1.41, 3.0), "Exponential": (2.0, 6.0)}
# noise mean divided by its standard deviation: one-sided noise also brightens the picture
BIAS = {"Gaussian": 0.0, "Uniform": 0.0, "Rayleigh": 1.913, "Gamma (Erlang)": 1.414, "Exponential": 1.0}


def estimate_noise(img, size=16):
    """Look only at the flattest blocks: whatever varies there must be noise.

    Returns (sigma, skewness, kurtosis), or None if the image has no usable flat area.
    """
    h, w = img.shape[0] // size * size, img.shape[1] // size * size
    if h < 64 or w < 64:
        return None
    cut = lambda a: a[:h, :w].reshape(h // size, size, w // size, size, -1).swapaxes(1, 2).reshape(-1, size, size, 3)
    raw = cut(img).astype(np.float64)
    smooth = cut(cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2)).astype(np.float64)
    clipped = ((raw <= 1) | (raw >= 254)).mean((1, 2, 3))
    usable = np.nonzero(clipped < 0.01)[0]
    if len(usable) < 8:
        return None
    flatness = smooth[usable].std((1, 2)).mean(1)
    pick = usable[np.argsort(flatness)[:max(8, len(usable) // 20)]]

    # remove any gentle slope inside each block
    t = np.arange(size) - (size - 1) / 2
    yy, xx = np.meshgrid(t, t, indexing="ij")
    plane = np.column_stack([np.ones(size * size), xx.ravel(), yy.ravel()])
    v = raw[pick].transpose(0, 3, 1, 2).reshape(-1, size * size)
    res = (v - (v @ np.linalg.pinv(plane).T) @ plane.T).reshape(-1, size, size)
    sd = res.std((1, 2))
    sigma = float(np.median(sd))
    if sigma < 0.5:
        return 0.0, 0.0, 0.0
    # real noise is random from pixel to pixel; texture is not
    rho = np.median((res[:, :, 1:] * res[:, :, :-1]).mean((1, 2)) / np.maximum(sd**2, 1e-9))
    if abs(rho) > 0.35:
        return 0.0, 0.0, 0.0
    res = res[np.abs(sd / sigma - 1) < 0.4]          # blocks that agree with each other
    z = res.ravel() / res.std()
    return sigma, float((z**3).mean()), float((z**4).mean() - 3)


def classify_noise(skew, kurt):
    """Nearest theoretical shape. Kurtosis is noisier to measure, so it counts less."""
    return min(SHAPES, key=lambda n: abs(skew - SHAPES[n][0]) + 0.3 * abs(kurt - SHAPES[n][1]))


def lighting_slope(img):
    """Fit a smooth surface to the brightest part of each tile.
    Returns (how well it fits 0..1, brightest / darkest)."""
    y = luminance(img)
    n = 12
    if min(y.shape) < n * 8:
        return 0.0, 1.0
    tiles = np.array([[np.percentile(t, 90) for t in np.array_split(r, n, axis=1)]
                      for r in np.array_split(y, n, axis=0)])
    g = np.linspace(-1, 1, n)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    a = np.column_stack([np.ones(n * n), xx.ravel(), yy.ravel(), xx.ravel()**2, yy.ravel()**2, (xx * yy).ravel()])
    v = tiles.ravel()
    fit = a @ np.linalg.lstsq(a, v, rcond=None)[0]
    spread = ((v - v.mean()) ** 2).sum()
    r2 = 1 - ((v - fit) ** 2).sum() / spread if spread > 1 else 0.0
    return float(r2), float(max(fit.max(), 1) / max(fit.min(), 8))


def auto_fix(img):
    """Returns (repaired image, list of Findings). Repairs run in a fixed order,
    noise first, because sharpening or stretching would amplify it."""
    found = []
    out = img

    impulses = noise.impulse_mask(out)
    share = 100 * impulses.mean()
    if share > 0.3:
        out = noise.adaptive_median(out)
        found.append(Finding("Salt & pepper noise", f"{share:.1f}% of pixels are pure black or white and unlike their neighbours",
                             "Adaptive median filter",
                             "A median ignores extreme values. Only the damaged pixels are replaced, so detail stays sharp."))

    est = estimate_noise(out)
    if est and est[0] > 4:
        sigma, skew, kurt = est
        kind = classify_noise(skew, kurt)
        bias = BIAS[kind] * sigma
        k = 5 if sigma < 20 else 7
        out = noise.adaptive_wiener(out, k, sigma)
        why = "It averages flat areas strongly but leaves edges alone."
        if bias:
            out = clip8(out.astype(np.float32) - bias)
            why += f" {kind} noise only adds light, so the average excess of {bias:.0f} levels was also subtracted."
        found.append(Finding(f"{kind} noise (best match)", f"strength {sigma:.1f} levels, skewness {skew:.2f}, kurtosis {kurt:.2f} in flat areas",
                             f"Adaptive local filter, {k}x{k}", why))

    r2, ratio = lighting_slope(out)
    if r2 > 0.8 and ratio > 1.6:
        out = adjust.illumination(out, max(40, min(out.shape[:2]) / 8))
        found.append(Finding("Uneven lighting", f"the brightest area is {ratio:.1f} times as bright as the darkest, changing smoothly",
                             "Divide by the estimated background", "Lighting multiplies an image, so division removes it."))

    y = luminance(out)
    p1, p5, p99 = np.percentile(y, [1, 5, 99])
    if p99 - p1 < 130:
        out = adjust.stretch(out, 0.5, 99.5)
        found.append(Finding("Low contrast", f"98% of pixels lie between {p1:.0f} and {p99:.0f} out of 255",
                             "Contrast stretching", "It spreads the used range over the whole 0-255 range."))
        y = luminance(out)
        p5 = np.percentile(y, 5)
    mean = float(y.mean())
    if mean < 75:
        g = float(np.clip(np.log(105 / 255) / np.log(max(mean, 2) / 255), 0.4, 1))
        out = adjust.gamma(out, g)
        found.append(Finding("Too dark", f"average brightness is {mean:.0f} out of 255", f"Gamma correction, {g:.2f}",
                             "Gamma below 1 lifts shadows much more than highlights, so bright areas do not burn out."))
    elif mean > 190 and p5 > 120:
        g = float(np.clip(np.log(150 / 255) / np.log(mean / 255), 1, 2.5))
        out = adjust.gamma(out, g)
        found.append(Finding("Too bright", f"average brightness is {mean:.0f} out of 255", f"Gamma correction, {g:.2f}",
                             "Gamma above 1 darkens the middle tones."))

    noisy = any("noise" in f.problem for f in found)
    sharpness = float(cv2.Laplacian(luminance(img), cv2.CV_32F).var())
    if not noisy and sharpness < 40 and float(luminance(img).std()) > 15:
        out = filters.unsharp(out, 2.0, 1.2)
        found.append(Finding("Soft or blurred", f"Laplacian variance is only {sharpness:.0f}", "Unsharp masking",
                             "It adds back the difference between the image and its blurred copy. It cannot restore detail that is truly gone."))
    return out, found

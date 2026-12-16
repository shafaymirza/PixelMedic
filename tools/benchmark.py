"""Measure how well the standout features work. Run:  python tools/benchmark.py

Writes docs/results.json and the graphs in docs/img/.
Auto-fix was tuned while looking at astronaut, coffee, chelsea and camera, so it is
scored here on DIFFERENT photos. All noise uses fixed random seeds (repeatable).
"""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from skimage import data, io

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import autofix, selfheal                         # noqa: E402
from processing import analyze, combine, noise                 # noqa: E402
from processing.common import load_image, to_rgb               # noqa: E402

IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
SK = Path(data.__file__).parent
PW = "bench"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def photo(name):
    a = io.imread(SK / name)
    a = a[..., :3] if a.ndim == 3 else to_rgb(a)
    if max(a.shape) > 900:
        f = 900 / max(a.shape)
        a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return a.copy()


HEAL = {"Portrait": photo("astronaut.png"), "Coffee": photo("coffee.png"), "Cat": photo("chelsea.png"),
        "Marksheet": load_image(ROOT / "samples" / "01_marksheet_original.png")}
HELD_OUT = {n.split(".")[0]: photo(n) for n in
            ("motorcycle_left.png", "rocket.jpg", "coins.png", "cell.png", "ihc.png", "brick.png", "moon.png", "retina.jpg")}


def heal_tests():
    res = {"invisible": {}, "time": {}}
    for name, im in HEAL.items():
        t = time.perf_counter()
        p = selfheal.protect(im, PW)
        t1 = time.perf_counter()
        selfheal.verify(p, PW)
        h, w = im.shape[:2]
        res["invisible"][name] = round(analyze.psnr(im, p[:h, :w]), 2)
        res["time"][name] = [round(t1 - t, 2), round(time.perf_counter() - t1, 2)]

    # random edits: is every touched block flagged, and nothing else?
    rng = np.random.default_rng(1)
    touched = found = false = total_ok = 0
    for im in HEAL.values():
        p = selfheal.protect(im, PW)
        for _ in range(25):
            q = p.copy()
            h, w = rng.integers(3, 120, 2)
            y, x = rng.integers(0, p.shape[0] - h), rng.integers(0, p.shape[1] - w)
            q[y:y + h, x:x + w] = rng.integers(0, 256, (h, w, 3) if rng.random() < .5 else 3)
            diff = (q != p).any(2)
            truth = diff.reshape(p.shape[0] // 8, 8, p.shape[1] // 8, 8).any((1, 3))
            bad = selfheal.verify(q, PW).bad
            touched += int(truth.sum())
            found += int((bad & truth).sum())
            false += int((bad & ~truth).sum())
            total_ok += int((~truth).sum())
    res["detection"] = {"edits": 100, "touched_blocks": touched, "found": found, "untouched_blocks": total_ok, "false_alarms": false}

    levels = [5, 10, 20, 30, 40, 50, 60, 70, 80]
    res["levels"] = levels
    for mode in ("one area", "scattered"):
        rec, qual = [], []
        for lv in levels:
            r, q_ = [], []
            for im in HEAL.values():
                p = selfheal.protect(im, PW)
                rows, cols = p.shape[0] // 8, p.shape[1] // 8
                mask = np.zeros((rows, cols), bool)
                if mode == "one area":
                    mask[:round(rows * lv / 100)] = True
                else:
                    mask.ravel()[np.random.default_rng(lv).choice(rows * cols, round(rows * cols * lv / 100), False)] = True
                px = np.repeat(np.repeat(mask, 8, 0), 8, 1)
                e = p.copy()
                e[px] = 128
                rep = selfheal.verify(e, PW)
                r.append(1 - rep.lost.sum() / rep.bad.sum())
                q_.append(analyze.psnr(p, rep.healed))
            rec.append(round(100 * float(np.mean(r)), 1))
            qual.append(round(float(np.mean(q_)), 1))
        res[mode] = {"recovered": rec, "psnr": qual}

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for mode, c, m in (("one area", "#1b8573", "o"), ("scattered", "#c7652b", "s")):
        ax[0].plot(levels, res[mode]["recovered"], color=c, marker=m, label=mode)
        ax[1].plot(levels, res[mode]["psnr"], color=c, marker=m, label=mode)
    ax[0].set(title="Edited blocks recovered", xlabel="Part of the image edited (%)", ylabel="Recovered (%)", ylim=(0, 105))
    ax[1].set(title="Quality of the healed image", xlabel="Part of the image edited (%)", ylabel="PSNR (dB)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(IMG / "chart_heal.png", dpi=170)
    return res


def autofix_tests():
    kinds = noise.NOISES
    conf = {k: {} for k in kinds}
    before, after, best = [], [], []
    detected = runs = 0
    for n, (name, im) in enumerate(HELD_OUT.items()):
        for k in kinds:
            for lv in ((10, 18, 28) if k != "Salt & pepper" else (3, 8, 15)):
                bad = noise.add_noise(im, k, lv, seed=1000 + n)
                out, found = autofix.auto_fix(bad)
                named = [f.problem.split(" noise")[0] for f in found if "noise" in f.problem]
                got = "Salt & pepper" if "Salt & pepper" in named else (named[0] if named else "none")
                conf[k][got] = conf[k].get(got, 0) + 1
                runs += 1
                detected += bool(named)
                # for a fair denoising score, switch off the contrast/brightness repairs
                den = denoise_only(bad)
                before.append(analyze.psnr(im, bad))
                after.append(analyze.psnr(im, den))
                options = [f(bad, s) for s in (3, 5) for f in (noise.arithmetic_mean, noise.geometric_mean, noise.median)]
                best.append(max(analyze.psnr(im, o) for o in options))
    clean_false = [n for n, im in HELD_OUT.items() if any("noise" in f.problem for f in autofix.auto_fix(im)[1])]
    right = sum(conf[k].get(k, 0) for k in kinds)
    b, a, m = (np.array(v) for v in (before, after, best))
    return {"photos": list(HELD_OUT), "runs": runs, "detected": detected, "named_correctly": right, "confusion": conf,
            "clean_called_noisy": clean_false, "psnr_before": round(float(b.mean()), 2), "psnr_after": round(float(a.mean()), 2),
            "psnr_best_fixed_filter": round(float(m.mean()), 2), "beats_best_fixed_filter": int((a > m).sum()),
            "worse_than_input": int((a < b).sum())}


def denoise_only(img):
    """The noise part of auto_fix, on its own."""
    from unittest.mock import patch
    same = lambda i, *a, **k: i
    with patch.multiple(autofix.adjust, illumination=same, stretch=same, gamma=same), \
            patch.object(autofix.filters, "unsharp", same):
        return autofix.auto_fix(img)[0]


def average_test():
    im = to_rgb(data.camera())
    ks = [1, 2, 4, 8, 16, 32]
    shots = [noise.add_noise(im, "Gaussian", 20, s) for s in range(32)]
    f = im.astype(float)
    sd = [round(float((np.mean([x.astype(float) for x in shots[:k]], 0) - f).std()), 2) for k in ks]
    theory = [round(sd[0] / k**.5, 2) for k in ks]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(ks, theory, color="#8a929b", ls="--", label="Theory: noise ÷ √K")
    ax.plot(ks, sd, color="#1b8573", marker="o", lw=0, label="Measured")
    ax.set(title="Averaging K photos", xlabel="Number of photos K", ylabel="Noise (std. dev.)", ylim=(0, None))
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMG / "chart_average.png", dpi=170)
    return {"K": ks, "measured": sd, "theory": theory}


if __name__ == "__main__":
    out = {"heal": heal_tests(), "autofix": autofix_tests(), "average": average_test()}
    (ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))

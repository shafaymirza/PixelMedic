"""Create every demo image in samples/. Run:  python tools/make_samples.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from features import selfheal                                   # noqa: E402
from processing import adjust, noise, transform                 # noqa: E402
from processing.common import save_image, to_rgb                # noqa: E402

OUT = ROOT / "samples"
F = "C:/Windows/Fonts/"
PASSWORD = "demo123"
ROWS = [("CS-101", "Introduction to Programming", 4, 88, "A"), ("CS-205", "Data Structures", 4, 81, "A-"),
        ("CS-230", "Database Systems", 3, 62, "C+"), ("CS-310", "Digital Image Processing", 3, 47, "F"),
        ("MT-120", "Linear Algebra", 3, 74, "B"), ("HU-100", "Technical Writing", 2, 69, "B-")]


def font(size, bold=False):
    return ImageFont.truetype(F + ("arialbd.ttf" if bold else "arial.ttf"), size)


def marksheet(dip=(47, "F")):
    """A made-up result card from a made-up university."""
    w, h = 1120, 800
    im = Image.new("RGB", (w, h), (252, 250, 244))
    d = ImageDraw.Draw(im)
    d.rectangle((16, 16, w - 17, h - 17), outline=(30, 70, 110), width=4)
    d.text((w / 2, 70), "SAMPLE UNIVERSITY", font=font(44, True), fill=(30, 70, 110), anchor="mm")
    d.text((w / 2, 116), "Semester Result Card (demo document)", font=font(24), fill=(80, 80, 80), anchor="mm")
    d.text((60, 160), "Student: Demo Student", font=font(24), fill="black")
    d.text((60, 196), "Roll no: 00-000000-000", font=font(24), fill="black")
    cols = [60, 220, 660, 800, 940, 1060]
    top, rh = 250, 66
    d.rectangle((cols[0], top, cols[-1], top + rh), fill=(30, 70, 110))
    for x, t in zip(cols, ("Code", "Course", "Credits", "Marks", "Grade")):
        d.text((x + 14, top + rh / 2), t, font=font(26, True), fill="white", anchor="lm")
    for i, (code, course, cr, mk, gr) in enumerate(ROWS, 1):
        if "Image" in course:
            mk, gr = dip
        y = top + i * rh
        if i % 2 == 0:
            d.rectangle((cols[0], y, cols[-1], y + rh), fill=(236, 240, 244))
        for x, t, b in ((0, code, 0), (1, course, 0), (2, str(cr), 0), (3, str(mk), 1), (4, gr, 1)):
            d.text((cols[x] + 14, y + rh / 2), t, font=font(27, bool(b)), fill="black", anchor="lm")
    for i in range(len(ROWS) + 2):
        d.line((cols[0], top + i * rh, cols[-1], top + i * rh), fill=(120, 130, 140), width=2)
    for x in cols:
        d.line((x, top, x, top + (len(ROWS) + 1) * rh), fill=(120, 130, 140), width=2)
    return np.array(im)


def main():
    OUT.mkdir(exist_ok=True)
    put = lambda name, img: save_image(OUT / name, img)
    astro, coffee, cat, cam = data.astronaut(), data.coffee(), data.chelsea(), to_rgb(data.camera())

    sheet = marksheet()
    put("01_marksheet_original.png", sheet)
    prot = selfheal.protect(sheet, PASSWORD)
    put("02_marksheet_protected.png", prot)
    # The same edit a person would make in Paint: cover the marks and type new ones.
    fake = marksheet((92, "A"))
    pad = np.pad(fake, ((0, prot.shape[0] - fake.shape[0]), (0, prot.shape[1] - fake.shape[1]), (0, 0)), mode="edge")
    edited = prot.copy()
    diff = (pad != np.pad(sheet, ((0, prot.shape[0] - sheet.shape[0]), (0, prot.shape[1] - sheet.shape[1]), (0, 0)),
                          mode="edge")).any(2)
    ys, xs = np.nonzero(diff)
    for lo, hi in ((805, 930), (945, 1055)):
        y0, y1 = ys.min() - 4, ys.max() + 5
        edited[y0:y1, lo:hi] = pad[y0:y1, lo:hi]
    put("03_marksheet_tampered.png", edited)

    put("04_portrait.png", astro)
    put("05_noisy_salt_pepper.png", noise.add_noise(astro, "Salt & pepper", 8, 1))
    put("06_noisy_gaussian.png", noise.add_noise(coffee, "Gaussian", 22, 2))
    put("07_noisy_exponential.png", noise.add_noise(cat, "Exponential", 22, 3))
    put("08_too_dark.png", adjust.gamma(cat, 2.4))
    put("09_low_contrast.png", adjust.brightness_contrast(coffee, 20, -65))
    put("10_uneven_lighting_page.png", to_rgb(data.page()))
    put("11_coins_grayscale.png", to_rgb(data.coins()))

    # a dim, noisy, slightly shaky burst
    (OUT / "burst").mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    base = adjust.brightness_contrast(cam, -25, -20)
    for i in range(12):
        dx, dy = (0, 0) if i == 0 else rng.integers(-6, 7, 2)
        shot = noise.add_noise(transform.translate(base, int(dx), int(dy)), "Gaussian", 35, 100 + i)
        put(f"burst/shot_{i + 1:02d}.png", shot)

    # two versions of one scene
    (OUT / "changes").mkdir(exist_ok=True)
    put("changes/scene_before.png", coffee)
    after = coffee.copy()
    after[40:110, 430:540] = coffee[40:110, 300:410]
    after[300:360, 60:130] = (190, 60, 50)
    put("changes/scene_after.png", noise.add_noise(after, "Gaussian", 3, 9))
    (OUT / "README.txt").write_text(
        f"Password for the protected marksheet: {PASSWORD}\n"
        "All people, marks and the university on the marksheet are made up.\n"
        "Photos come from the scikit-image sample collection.\n", encoding="utf-8")
    print("samples ready")


if __name__ == "__main__":
    main()

"""Checks on the engine. Run:  python -m pytest"""
import cv2
import numpy as np
import pytest
from scipy import ndimage
from skimage import data
from skimage.metrics import peak_signal_noise_ratio

from features import autofix, selfheal
from processing import adjust, analyze, combine, filters, noise, transform
from processing.common import load_image, save_image, to_rgb
from registry import TOOLS

IMG = data.astronaut()
PW = "secret"


# ---- our code against trusted libraries

@pytest.mark.parametrize("k", [filters.SOBEL_X, filters.PREWITT_Y, filters.LAPLACIAN_4, np.arange(25).reshape(5, 5)])
def test_convolution_matches_scipy(k):
    ours = filters.convolve(IMG[..., 0], k)
    assert np.allclose(ours, ndimage.convolve(IMG[..., 0].astype(float), k), atol=0.05)


@pytest.mark.parametrize("k", [3, 5, 9])
def test_box_mean_matches_scipy(k):
    assert np.allclose(noise.box_mean(IMG[..., 1], k), ndimage.uniform_filter(IMG[..., 1].astype(float), k))


def test_bilinear_matches_opencv():
    ours = transform.resize(IMG, 150, 200, "Bilinear").astype(int)
    assert np.abs(ours - cv2.resize(IMG, (768, 1024), interpolation=cv2.INTER_LINEAR)).max() <= 2


def test_median_by_sorting_matches_opencv():
    ours = noise.ordered_windows(IMG, 3, 4)[2:-2, 2:-2]
    assert np.array_equal(ours, cv2.medianBlur(IMG, 3)[2:-2, 2:-2])


def test_equalization_matches_opencv():
    g = IMG[..., 0]
    assert np.abs(adjust.equalize_table(g)[g].astype(int) - cv2.equalizeHist(g)).max() <= 1


def test_psnr_matches_skimage():
    n = noise.add_noise(IMG, "Gaussian", 10)
    assert analyze.psnr(IMG, n) == pytest.approx(peak_signal_noise_ratio(IMG, n))


# ---- geometry

def test_rotation_there_and_back():
    assert np.array_equal(transform.rotate(transform.rotate(IMG, 90), -90), IMG)
    assert np.array_equal(transform.rotate(IMG, 360), IMG)


def test_rotation_is_counter_clockwise():
    m = cv2.getRotationMatrix2D((255.5, 255.5), 30, 1)
    assert analyze.psnr(transform.rotate(IMG, 30, expand=False), cv2.warpAffine(IMG, m, (512, 512))) > 35


@pytest.mark.parametrize("method", transform.METHODS)
def test_identity(method):
    assert np.array_equal(transform.warp_affine(IMG, [[1, 0, 0], [0, 1, 0]], method=method), IMG)
    assert np.array_equal(transform.resize(IMG, 100, 100, method), IMG)


def test_flip_twice():
    for d in ("Horizontal", "Vertical", "Both"):
        assert np.array_equal(transform.flip(transform.flip(IMG, d), d), IMG)


def test_impossible_settings_are_reported():
    with pytest.raises(ValueError):
        transform.crop(IMG, 60, 0, 60, 0)
    with pytest.raises(ValueError):
        transform.shear(IMG, 1, 0.99)


# ---- tones, noise, arithmetic

def test_do_nothing_settings():
    assert np.array_equal(adjust.gamma(IMG, 1), IMG)
    assert np.array_equal(adjust.brightness_contrast(IMG, 0, 0), IMG)
    assert np.array_equal(adjust.negative(adjust.negative(IMG)), IMG)
    assert np.array_equal(adjust.quantize(IMG, 8), IMG)
    assert np.array_equal(adjust.pixelate(IMG, 1), IMG)
    assert np.array_equal(adjust.hdr(IMG, 0), IMG)


@pytest.mark.parametrize("kind", noise.NOISES[:1] + noise.NOISES[2:])
def test_noise_level(kind):
    flat = np.full((256, 256, 3), 110, np.uint8)
    assert noise.add_noise(flat, kind, 12).std() == pytest.approx(12, rel=0.05)


def test_averaging_follows_sqrt_k():
    flat = np.full((256, 256, 3), 128, np.uint8)
    shots = [noise.add_noise(flat, "Gaussian", 20, s) for s in range(16)]
    assert combine.average(shots[0], shots[1:], align=False).std() == pytest.approx(5, rel=0.06)


@pytest.mark.parametrize("dx,dy", [(2, 0), (-3, 0), (0, -2), (0, 3), (-5, 4)])
def test_registration(dx, dy):
    moved = noise.add_noise(transform.translate(IMG, dx, dy), "Gaussian", 15)
    assert combine.find_shift(IMG, moved) == (-dx, -dy)


def test_contra_harmonic_special_cases():
    assert np.abs(noise.contra_harmonic(IMG, 3, 0).astype(int) - noise.arithmetic_mean(IMG, 3)).max() <= 1
    assert np.abs(noise.contra_harmonic(IMG, 3, -1).astype(int) - noise.harmonic_mean(IMG, 3)).max() <= 1


def test_adaptive_median_beats_median():
    n = noise.add_noise(IMG, "Salt & pepper", 10)
    assert analyze.psnr(IMG, noise.adaptive_median(n)) > analyze.psnr(IMG, noise.median(n, 3)) + 3


def test_watermark_comes_back():
    dark = adjust.brightness_contrast(IMG, -60, -40)
    got = combine.extract_watermark(combine.watermark(dark, "HELLO", 30), dark)[..., 0] > 0
    assert (got == (combine.text_mask(IMG.shape, "HELLO") > 0)).mean() > 0.97


# ---- bit planes and pixel paths

def test_planes_add_up_and_pack():
    g = IMG[..., 0]
    assert np.array_equal(sum(((g >> b) & 1).astype(int) << b for b in range(8)), g)
    assert np.array_equal(analyze.unpack_plane(analyze.pack_plane(g, 7), g.shape), (g >> 7) & 1)


def test_lab3_paths():
    t4 = np.array([[3, 1, 0, 2, 3], [0, 1, 1, 2, 0], [2, 0, 2, 1, 3], [1, 3, 1, 2, 0], [0, 2, 0, 1, 2]])
    path = analyze.find_path(np.isin(t4, (1, 2)), (1, 1), (3, 3), "4")
    assert path[0] == (1, 1) and path[-1] == (3, 3) and len(path) == 5
    assert all(abs(a - c) + abs(b - d) == 1 for (a, b), (c, d) in zip(path, path[1:]))
    v = np.array([[1, 1], [0, 1]], bool)
    assert len(analyze.find_path(v, (0, 0), (1, 1), "8")) == 2
    assert len(analyze.find_path(v, (0, 0), (1, 1), "m")) == 3      # the diagonal is not allowed here
    assert analyze.find_path(np.eye(2, dtype=bool), (0, 0), (1, 1), "4") is None
    assert len(analyze.find_path(np.eye(2, dtype=bool), (0, 0), (1, 1), "m")) == 2


def test_region_labelling():
    m = np.zeros((6, 6), bool)
    m[0, 0] = m[1, 1] = m[4, 4] = True
    assert sorted(len(r) for r in analyze.label_regions(m)) == [1, 2]


# ---- Protect & Heal

def test_protect_is_invisible_and_authentic():
    p = selfheal.protect(IMG, PW)
    assert analyze.psnr(IMG, p) > 43
    assert np.abs(p.astype(int) - IMG).max() <= 3
    assert selfheal.verify(p, PW).intact


def test_survives_saving_as_png(tmp_path):
    f = tmp_path / "تصویر.png"                    # a non-English file name on purpose
    p = selfheal.protect(IMG, PW)
    save_image(f, p)
    assert np.array_equal(load_image(f), p)


def test_unprotected_wrong_password_jpeg_crop():
    p = selfheal.protect(IMG, PW)
    jpg = cv2.imdecode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1)
    for img, pw in ((IMG, PW), (p, "wrong"), (jpg, PW), (p[8:], PW), (p[:-3], PW), (p[:, ::-1].copy(), PW)):
        assert not selfheal.verify(img, pw).recognised


def test_one_changed_bit_is_found():
    p = selfheal.protect(IMG, PW)
    rng = np.random.default_rng(0)
    for _ in range(25):
        y, x, c, b = rng.integers(512), rng.integers(512), rng.integers(3), rng.integers(8)
        q = p.copy()
        q[y, x, c] ^= np.uint8(1 << b)
        bad = selfheal.verify(q, PW).bad
        assert bad.sum() == 1 and bad[y // 8, x // 8]


def test_copy_move_is_found():
    p = selfheal.protect(IMG, PW)
    q = p.copy()
    q[0:64, 0:64] = p[200:264, 200:264]
    assert selfheal.verify(q, PW).bad.sum() == 64


@pytest.mark.parametrize("y,x,h,w", [(0, 0, 256, 512), (0, 0, 512, 256), (100, 200, 120, 90), (400, 400, 112, 112)])
def test_edit_up_to_half_heals_fully(y, x, h, w):
    q = selfheal.protect(IMG, PW)
    q[y:y + h, x:x + w] = 255
    r = selfheal.verify(q, PW)
    assert r.bad.any() and not r.lost.any()
    outside = np.ones((512, 512), bool)
    outside[y // 8 * 8:-(-(y + h) // 8) * 8, x // 8 * 8:-(-(x + w) // 8) * 8] = False
    assert np.array_equal(r.healed[outside], q[outside])
    assert analyze.psnr(IMG, r.healed) > 30


def test_too_much_damage_is_admitted():
    q = selfheal.protect(IMG, PW)
    q[:480] = 0
    assert selfheal.verify(q, PW).lost.any()


@pytest.mark.parametrize("size", [(32, 32), (33, 47), (40, 200), (101, 64)])
def test_odd_sizes(size):
    p = selfheal.protect(IMG[:size[0], :size[1]], PW)
    assert selfheal.verify(p, PW).intact
    p[4:9, 4:9] ^= 255
    r = selfheal.verify(p, PW)
    assert r.bad.sum() == 4 and not r.lost.any()


def test_layout_is_one_to_one():
    for rows, cols in ((4, 4), (5, 6), (13, 8), (64, 64)):
        for host in selfheal._layout(rows, cols, b"k" * 32):
            assert sorted(host) == list(range(rows * cols))
            assert (host != np.arange(rows * cols)).all()


# ---- Auto-fix

def test_clean_photos_are_not_called_noisy():
    for name in ("astronaut", "coffee", "chelsea", "brick", "grass", "rocket"):
        a = getattr(data, name)()
        _, found = autofix.auto_fix(to_rgb(a) if a.ndim == 2 else a)
        assert not any("noise" in f.problem for f in found), name


@pytest.mark.parametrize("kind", noise.NOISES)
def test_noise_is_found_and_reduced(kind):
    n = noise.add_noise(IMG, kind, 15, seed=5)
    out, found = autofix.auto_fix(n)
    assert any("noise" in f.problem for f in found)
    assert analyze.psnr(IMG, out) > analyze.psnr(IMG, n) + 3


def test_dark_photo_is_brightened():
    out, found = autofix.auto_fix(adjust.gamma(IMG, 3))
    assert any(f.problem == "Too dark" for f in found) and out.mean() > 80


# ---- every tool, on awkward images

@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.name)
@pytest.mark.parametrize("kind", ["photo", "tiny", "black", "white"])
def test_every_tool_runs(tool, kind):
    img = {"photo": IMG[:120, :160], "tiny": IMG[:9, :11], "black": np.zeros((40, 50, 3), np.uint8),
           "white": np.full((40, 50, 3), 255, np.uint8)}[kind].copy()
    keep = img.copy()
    second = data.coffee()
    for which in ("default", "lo", "hi"):
        vals = {}
        for p in tool.params:
            vals[p.key] = p.default
            if p.kind == "image":
                vals[p.key] = second
            elif p.kind == "images":
                vals[p.key] = [second, img]
            elif which != "default" and p.kind in ("int", "float"):
                vals[p.key] = int(getattr(p, which)) if p.kind == "int" else float(getattr(p, which))
            elif which != "default" and p.kind == "choice":
                vals[p.key] = p.options[0 if which == "lo" else -1]
        try:
            with np.errstate(all="raise", under="ignore"):
                out = tool.run(img, vals)
        except ValueError:
            continue                              # a worded message for the user is fine
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3 and out.size
        assert np.array_equal(img, keep), "a tool must never change its input"

"""PROTECT & HEAL: a fragile, self-embedding watermark.

protect(image, password)  hides a check code and recovery data in the image
verify(image, password)   finds edited blocks and rebuilds them

Every 8x8 block has 64 pixels x 3 colours x 2 low bit planes = 384 hidden bits:

    | 64-bit check code | 160-bit copy of block A | 160-bit copy of block B |

The copies belong to OTHER, distant blocks. If a block is edited, its own hidden
bits are destroyed, but the copies of it stored elsewhere survive.
The hidden bits replace bit planes 0 and 1, which the eye cannot see (Lab 8).
"""
import hashlib
from dataclasses import dataclass, field

import cv2
import numpy as np

from processing.analyze import label_regions
from processing.common import clip8
from processing.transform import resize_to

B = 8                       # block size
TOP = np.uint8(0b11111100)  # the six visible bit planes
COPY_BITS = 160             # 16 luma x 7 bits + 8 chroma x 6 bits
CHECK_BITS = 64


# ---------- small tools ----------

def _key(password):
    """Turn any password into a 32-byte key (deliberately slow, to resist guessing)."""
    return hashlib.pbkdf2_hmac("sha256", password.encode(), b"PixelMedic-v1", 100_000)


def _to_blocks(img):
    h, w, c = img.shape
    return img.reshape(h // B, B, w // B, B, c).swapaxes(1, 2).reshape(-1, B, B, c)


def _from_blocks(blocks, rows, cols):
    return blocks.reshape(rows, cols, B, B, 3).swapaxes(1, 2).reshape(rows * B, cols * B, 3)


def _bits(values, n):
    """(N, m) integers -> (N, m*n) bits, most significant first."""
    shifts = np.arange(n - 1, -1, -1)
    return ((values[..., None].astype(np.int64) >> shifts) & 1).reshape(len(values), -1).astype(np.uint8)


def _ints(bits, n):
    b = bits.reshape(len(bits), -1, n).astype(np.int64)
    return b @ (1 << np.arange(n - 1, -1, -1))


def _ycc(rgb):
    f = rgb.astype(np.float32)
    y = f @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.stack([y, 128 + 0.564 * (f[..., 2] - y), 128 + 0.713 * (f[..., 0] - y)], -1)


def _rgb(ycc):
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128, ycc[..., 2] - 128
    r, b = y + cr / 0.713, y + cb / 0.564
    return np.stack([r, (y - 0.299 * r - 0.114 * b) / 0.587, b], -1)


def _layout(rows, cols, key):
    """host_a[i] / host_b[i] = the block that carries copy A / copy B of block i."""
    r, c = np.divmod(np.arange(rows * cols), cols)
    # Copy A: half an image away, so an edit smaller than half the picture
    # in either direction can never hit a block and its copy A together.
    host_a = ((r + rows // 2) % rows) * cols + (c + cols // 2) % cols
    # Copy B: a secret shuffle, as a second chance when edits are scattered.
    seed = int.from_bytes(hashlib.sha256(key + b"shuffle").digest()[:8], "big")
    host_b = np.random.Generator(np.random.PCG64(seed)).permutation(rows * cols)
    clash = np.nonzero(host_b == np.arange(rows * cols))[0]
    if len(clash) > 1:
        host_b[clash] = host_b[np.roll(clash, 1)]
    elif len(clash) == 1:
        i, j = clash[0], (clash[0] + 1) % (rows * cols)
        host_b[[i, j]] = host_b[[j, i]]
    return host_a, host_b


# ---------- recovery copy of a block ----------

def _small_ycc(top):
    """Shrink each block: 4x4 brightness and 2x2 colour (the eye is less picky about colour)."""
    n = len(top)
    ycc = _ycc(top.astype(np.float32) + 1.5)     # +1.5 = middle of the two missing bits
    luma = ycc[..., 0].reshape(n, 4, 2, 4, 2).mean((2, 4))
    chroma = ycc[..., 1:].reshape(n, 2, 4, 2, 4, 2).mean((2, 4))
    return luma, chroma


def _encode(luma, chroma):
    n = len(luma)
    q = lambda v, bits: np.clip(v / 2 ** (8 - bits), 0, 2**bits - 1).astype(np.int64).reshape(n, -1)
    return np.hstack([_bits(q(luma, 7), 7), _bits(q(chroma, 6), 6)])


def _decode(bits):
    n = len(bits)
    luma = _ints(bits[:, :112], 7).reshape(n, 4, 4) * 2.0 + 1
    chroma = _ints(bits[:, 112:], 6).reshape(n, 2, 2, 2) * 4.0 + 2
    return luma, chroma


def _check_codes(top, payload, key, rows, cols):
    """A 64-bit keyed BLAKE2b code for every block, over its visible bits, its hidden
    copies, its POSITION and the image size. So copying, moving or cropping shows up."""
    packed = np.packbits(payload, axis=1)
    out = np.empty((len(top), 8), np.uint8)
    for i in range(len(top)):
        m = hashlib.blake2b(key=key, digest_size=8)
        m.update(i.to_bytes(4, "big") + rows.to_bytes(4, "big") + cols.to_bytes(4, "big"))
        m.update(top[i].tobytes() + packed[i].tobytes())
        out[i] = np.frombuffer(m.digest(), np.uint8)
    return np.unpackbits(out, axis=1)


# ---------- protect ----------

def protect(img, password):
    """Return a protected copy that looks identical. Must be saved as PNG or BMP."""
    h, w = img.shape[:2]
    if h < 32 or w < 32:
        raise ValueError("The image must be at least 32 x 32 pixels.")
    img = np.pad(img, ((0, -h % B), (0, -w % B), (0, 0)), mode="edge")
    rows, cols = img.shape[0] // B, img.shape[1] // B
    key = _key(password)
    top = _to_blocks(img) & TOP

    copies = _encode(*_small_ycc(top))
    host_a, host_b = _layout(rows, cols, key)
    payload = np.empty((len(top), 2 * COPY_BITS), np.uint8)
    payload[host_a, :COPY_BITS] = copies
    payload[host_b, COPY_BITS:] = copies

    check = _check_codes(top, payload, key, rows, cols)
    hidden = np.hstack([check, payload]).reshape(-1, B, B, 3, 2)
    return _from_blocks(top | (hidden[..., 0] << 1) | hidden[..., 1], rows, cols)


# ---------- verify and heal ----------

@dataclass
class Report:
    recognised: bool            # False: unprotected image, wrong password or re-compressed
    message: str
    bad: np.ndarray = None      # (rows, cols) True where a block was edited
    lost: np.ndarray = None     # (rows, cols) True where it could not be recovered
    overlay: np.ndarray = None  # the image with edited areas marked
    healed: np.ndarray = None   # the restored image
    regions: list = field(default_factory=list)  # (x, y, width, height)

    @property
    def intact(self):
        return self.recognised and not self.bad.any()


_NOT_OURS = ("No valid protection was found. Possible reasons: the password is wrong, the image was "
             "never protected, it was resized or cropped, or it was saved as JPEG.")


def verify(img, password):
    h, w = img.shape[:2]
    if h % B or w % B or h < 32 or w < 32:
        return Report(False, _NOT_OURS)
    rows, cols = h // B, w // B
    key = _key(password)
    blocks = _to_blocks(img)
    top = blocks & TOP
    hidden = np.stack([(blocks >> 1) & 1, blocks & 1], -1).reshape(len(blocks), -1)
    payload = hidden[:, CHECK_BITS:]
    ok = (hidden[:, :CHECK_BITS] == _check_codes(top, payload, key, rows, cols)).all(1)
    # One accidental match has probability 2^-64, so even a few matches prove protection.
    if not ok.any():
        return Report(False, _NOT_OURS)

    bad = ~ok
    if not bad.any():
        return Report(True, "Authentic: every block is exactly as it was when protected.",
                      bad.reshape(rows, cols), bad.reshape(rows, cols), img.copy(), img.copy())

    luma, chroma = _small_ycc(top)
    host_a, host_b = _layout(rows, cols, key)
    use_a = bad & ok[host_a]
    use_b = bad & ~use_a & ok[host_b]
    lost = bad & ~use_a & ~use_b
    for use, host, part in ((use_a, host_a, slice(0, COPY_BITS)),
                            (use_b, host_b, slice(COPY_BITS, None))):
        if use.any():
            luma[use], chroma[use] = _decode(payload[host[use]][:, part])

    # Join the small blocks into small pictures and enlarge them with OUR bicubic (Lab 5).
    join = lambda a, s: a.reshape(rows, cols, s, s, -1).swapaxes(1, 2).reshape(rows * s, cols * s, -1)
    ycc = np.concatenate([resize_to(join(luma, 4), h, w, "Bicubic"),
                          resize_to(join(chroma, 2), h, w, "Bilinear")], axis=2)
    rebuilt = clip8(_rgb(ycc))

    bad_px = np.repeat(np.repeat(bad.reshape(rows, cols), B, 0), B, 1)
    lost_px = np.repeat(np.repeat(lost.reshape(rows, cols), B, 0), B, 1)
    healed = img.copy()
    healed[bad_px] = rebuilt[bad_px]
    if lost.any() and not lost.all():
        healed = cv2.inpaint(healed, lost_px.astype(np.uint8), 4, cv2.INPAINT_TELEA)

    bad_map, lost_map = bad.reshape(rows, cols), lost.reshape(rows, cols)
    regions = []
    for reg in label_regions(bad_map):
        rc = np.array(reg)
        (y0, x0), (y1, x1) = rc.min(0), rc.max(0) + 1
        regions.append((int(x0 * B), int(y0 * B), int((x1 - x0) * B), int((y1 - y0) * B)))
    regions.sort(key=lambda r: -r[2] * r[3])

    overlay = img.copy()
    tint = np.where(lost_px[..., None], (120, 60, 200), (255, 40, 40))
    overlay[bad_px] = clip8(0.55 * img + 0.45 * tint)[bad_px]
    t = max(2, round(max(h, w) / 500))
    for x, y, rw, rh in regions[:200]:
        cv2.rectangle(overlay, (x, y), (x + rw - 1, y + rh - 1), (255, 40, 40), t)

    n, saved = int(bad.sum()), int(bad.sum() - lost.sum())
    msg = (f"EDITED: {n:,} of {len(bad):,} blocks ({100 * n / len(bad):.2f}%) in {len(regions)} "
           f"area{'s' if len(regions) != 1 else ''}. "
           f"Recovered {saved:,} of {n:,} blocks ({100 * saved / n:.0f}%).")
    if lost.any():
        msg += f" {int(lost.sum()):,} blocks could not be recovered and were filled in from their surroundings."
    return Report(True, msg, bad_map, lost_map, overlay, healed, regions)

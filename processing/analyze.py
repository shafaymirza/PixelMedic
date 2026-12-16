"""Measurements and pixel relationships (Labs 3, 4, 7 and 8)."""
from collections import deque

import cv2
import numpy as np

from .common import clip8, gray8, luminance, to_rgb


def mse(a, b):
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a, b):
    """10 log10(255^2 / MSE) in decibels. Higher means more alike."""
    e = mse(a, b)
    return float("inf") if e == 0 else 10 * np.log10(255**2 / e)


def ssim(a, b):
    """Structural similarity on luminance: 1.0 means identical structure."""
    x, y = luminance(a).astype(np.float64), luminance(b).astype(np.float64)
    blur = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = blur(x), blur(y)
    vx, vy = blur(x * x) - mx * mx, blur(y * y) - my * my
    c = blur(x * y) - mx * my
    c1, c2 = 6.5025, 58.5225
    s = ((2 * mx * my + c1) * (2 * c + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(s.mean())


def bit_plane(img, bit=7):
    return to_rgb(((gray8(img) >> int(bit)) & 1) * 255)


def bit_plane_sheet(img):
    """All eight planes in one picture: 7 6 5 4 / 3 2 1 0."""
    g = gray8(img)
    rows = [np.hstack([np.pad(((g >> b) & 1) * 255, 2, constant_values=128) for b in r])
            for r in ((7, 6, 5, 4), (3, 2, 1, 0))]
    sheet = np.vstack(rows).astype(np.uint8)
    f = min(1, 2400 / sheet.shape[1])
    if f < 1:
        sheet = cv2.resize(sheet, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return to_rgb(sheet)


def keep_top_planes(img, planes=3):
    """Rebuild the image from its highest bit planes only."""
    mask = (0xFF << (8 - int(planes))) & 0xFF
    return img & np.uint8(mask)


def pack_plane(gray, bit):
    """Compress one plane: eight 1-bit pixels per byte, zero padded (Lab 8)."""
    return np.packbits((gray >> bit) & 1)


def unpack_plane(packed, shape):
    n = shape[0] * shape[1]
    return np.unpackbits(packed)[:n].reshape(shape)


N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ND = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def find_path(valid, start, goal, adjacency="4"):
    """Shortest pixel path by breadth-first search. `valid` marks pixels in set V."""
    h, w = valid.shape
    ok = lambda r, c: 0 <= r < h and 0 <= c < w and valid[r, c]
    if not (ok(*start) and ok(*goal)):
        return None
    parent, queue = {start: None}, deque([start])
    while queue:
        r, c = cur = queue.popleft()
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1]
        steps = list(N4)
        if adjacency == "8":
            steps += ND
        elif adjacency == "m":
            # diagonal only if the two shared 4-neighbours are both outside V
            steps += [(dr, dc) for dr, dc in ND if not ok(r + dr, c) and not ok(r, c + dc)]
        for dr, dc in steps:
            nxt = (r + dr, c + dc)
            if nxt not in parent and ok(*nxt):
                parent[nxt] = cur
                queue.append(nxt)
    return None


def label_regions(mask):
    """8-connected component labelling. Returns a list of lists of (row, col)."""
    seen = np.zeros_like(mask, bool)
    regions = []
    for start in zip(*np.nonzero(mask)):
        if seen[start]:
            continue
        seen[start] = True
        queue, region = deque([tuple(map(int, start))]), []
        while queue:
            r, c = queue.popleft()
            region.append((r, c))
            for dr, dc in N4 + ND:
                y, x = r + dr, c + dc
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x] and not seen[y, x]:
                    seen[y, x] = True
                    queue.append((y, x))
        regions.append(region)
    return regions


def pixel_path(img, x1=10, y1=10, x2=90, y2=90, tolerance=60, adjacency="8"):
    """Draw the path between two points. V = intensities within `tolerance` of p."""
    g = gray8(img)
    f = min(1.0, 400 / max(g.shape))
    small = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else g
    h, w = small.shape
    at = lambda x, y: (round(y / 100 * (h - 1)), round(x / 100 * (w - 1)))
    p, q = at(x1, y1), at(x2, y2)
    valid = np.abs(small.astype(int) - int(small[p])) <= tolerance
    path = find_path(valid, p, q, adjacency)
    out = to_rgb(clip8(small * np.where(valid, 1.0, 0.35)))
    out = cv2.resize(out, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
    xy = lambda rc: (int((rc[1] + .5) * g.shape[1] / w), int((rc[0] + .5) * g.shape[0] / h))
    t = max(1, round(max(g.shape) / 350))
    if path:
        cv2.polylines(out, [np.array([xy(rc) for rc in path], np.int32)], False, (255, 210, 0), t)
    for rc, name, col in ((p, "p", (60, 220, 120)), (q, "q", (255, 80, 80))):
        cv2.circle(out, xy(rc), 4 * t, col, -1)
        cv2.putText(out, name, (xy(rc)[0] + 6 * t, xy(rc)[1]), cv2.FONT_HERSHEY_SIMPLEX, .5 * t, col, t)
    msg = f"{adjacency}-path: {len(path)} pixels" if path else f"No {adjacency}-connected path"
    cv2.putText(out, msg, (8, 18 * t), cv2.FONT_HERSHEY_SIMPLEX, .5 * t, (255, 255, 255), t)
    return out

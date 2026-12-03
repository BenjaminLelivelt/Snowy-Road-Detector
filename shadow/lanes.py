"""Step 3: road edges on snowy roads.

Two lane finders, both run on an edge map (raw Canny, or Canny with our shadow
edges removed):

classic_lanes   The standard course recipe (also what the CS 639 "Road Lane
                Detection" project used): keep the lower part of the image,
                probabilistic Hough, split segments by slope into a left and a
                right group, and average each group into one line.

road_model      A road model instead of "every straight line":
                1. Vanishing point. Every Hough segment votes for the points it
                   points at (Hough transform on a grid of candidate points).
                   Road edges, tire tracks and the sides of a straight path all
                   meet at one point; branches, fence posts and snow texture do
                   not agree on one.
                2. Road edges = two rays from that point. Each ray is scored by
                   edge support (edge pixels on the ray whose gradient is
                   perpendicular to it) plus colour contrast between the two
                   sides of the ray (road surface vs. snowbank / verge).
                   The best ray pointing left and the best ray pointing right
                   are the road edges.

All coordinates are in the 640-px working image.
"""
import cv2
import numpy as np

ROI_TOP = 0.45     # classic: ignore the top 45 % (sky, trees)
MIN_ANGLE = 20     # classic: drop near-horizontal segments (degrees)


# ---------------------------------------------------------------- settings
# Chosen by tune_lanes.py on the 10 development photos (data/road_edges.json) only;
# data/road_edges_test.json is never used to choose them. Each edge map (raw / shadows
# removed) gets its own tuned settings, so the comparison is fair.
ROAD_PARAMS = {
    "raw":   dict(sigma=2.5, seg_top=0.30, w_con=0.0, w_reg=2.0, low_pow=0.0, clutter_max=1.0),
    "clean": dict(sigma=2.5, seg_top=0.45, w_con=0.5, w_reg=4.0, low_pow=0.0, clutter_max=0.15),
}


# ---------------------------------------------------------------- edges for lane finding
LANE_SIGMA = 3.5   # coarse scale: snow grain and twigs blur away, road and snowbank borders stay


def coarse_edges(img_bgr, sigma=LANE_SIGMA):
    """Canny at a coarse scale, thresholds from the image's own gradient statistics."""
    g = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (0, 0), sigma)
    gf = g.astype(np.float32)
    mag = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1))
    hi = float(np.percentile(mag, 90))
    return cv2.Canny(g, 0.4 * hi, hi) > 0


def transfer_shadow_labels(coarse, fine_label, shadow=2, obj=1, r=3):
    """Label each coarse edge pixel by the majority of fine (step-2) labels within r px.

    Returns the coarse edge map with shadow edges removed.
    """
    k = np.ones((2 * r + 1, 2 * r + 1), np.float32)
    s = cv2.filter2D((fine_label == shadow).astype(np.float32), -1, k)
    o = cv2.filter2D((fine_label == obj).astype(np.float32), -1, k)
    return coarse & ~(s > o)


# ---------------------------------------------------------------- helpers
def hough_segments(edge_mask, top=0.0, thresh=40, min_len=40, max_gap=8):
    m = edge_mask.astype(np.uint8) * 255
    m[: int(top * m.shape[0])] = 0
    ls = cv2.HoughLinesP(m, 1, np.pi / 180, thresh, minLineLength=min_len, maxLineGap=max_gap)
    return np.zeros((0, 4), np.float32) if ls is None else ls.reshape(-1, 4).astype(np.float32)


def seg_angle(s):
    """Angle from horizontal, 0..90 degrees."""
    a = np.degrees(np.arctan2(np.abs(s[:, 3] - s[:, 1]), np.abs(s[:, 2] - s[:, 0])))
    return a


def line_x_at(line, ys):
    """x of the infinite line through (x1,y1,x2,y2) at rows ys (nan if horizontal)."""
    x1, y1, x2, y2 = map(float, line)
    if abs(y2 - y1) < 1e-6:
        return np.full(len(ys), np.nan)
    return x1 + (x2 - x1) * (np.asarray(ys, float) - y1) / (y2 - y1)


# ---------------------------------------------------------------- classic
def classic_lanes(edge_mask):
    """Average left-leaning and right-leaning Hough segments in the lower image."""
    h, w = edge_mask.shape
    s = hough_segments(edge_mask, ROI_TOP, 40, 50, 8)
    s = s[seg_angle(s) >= MIN_ANGLE] if len(s) else s
    out = {"segments": s, "left": None, "right": None}
    if not len(s):
        return out
    dx, dy = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
    slope = dy / np.where(np.abs(dx) < 1e-6, 1e-6, dx)       # image y grows downward
    mid_x = (s[:, 0] + s[:, 2]) / 2
    length = np.hypot(dx, dy)
    for side, sel in (("left", (slope < 0) & (mid_x < w / 2)), ("right", (slope > 0) & (mid_x >= w / 2))):
        if not sel.any():
            continue
        # length-weighted average of slope and intercept in x = a*y + b form
        a = dx[sel] / dy[sel]
        b = s[sel, 0] - a * s[sel, 1]
        wt = length[sel]
        A, B = np.average(a, weights=wt), np.average(b, weights=wt)
        y1, y2 = int(ROI_TOP * h), h - 1
        out[side] = (A * y1 + B, y1, A * y2 + B, y2)
    return out


# ---------------------------------------------------------------- road model
def vanishing_point(segs, h, w, step=4, tol_deg=2.0, y_range=(0.12, 0.70), topk=1, min_sep=40, weights=None):
    """Grid search for the point most segments point at (length-weighted, soft angle tolerance)."""
    if len(segs) < 2:
        return None, 0.0
    xs = np.arange(int(0.05 * w), int(0.95 * w), step, dtype=np.float32)
    ys = np.arange(int(y_range[0] * h), int(y_range[1] * h), step, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    cand = np.stack([gx.ravel(), gy.ravel()], 1)                     # (C, 2)
    mx, my = (segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2
    d = np.stack([segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]], 1)
    length = np.linalg.norm(d, axis=1)
    d = d / length[:, None]
    vote = length if weights is None else length * weights
    score = np.zeros(len(cand), np.float32)
    tol = np.radians(tol_deg)
    for i in range(len(segs)):
        v = cand - (mx[i], my[i])
        vn = np.linalg.norm(v, axis=1) + 1e-6
        cos = np.abs(v @ d[i]) / vn
        ang = np.arccos(np.clip(cos, -1, 1))
        below = max(segs[i, 1], segs[i, 3]) > cand[:, 1] + 10        # the segment must reach below the point
        score += np.where(below & (ang < 3 * tol), vote[i] * np.exp(-0.5 * (ang / tol) ** 2), 0)
    if topk == 1:
        k = int(np.argmax(score))
        return (float(cand[k, 0]), float(cand[k, 1])), float(score[k])
    # top-k local maxima, at least min_sep px apart
    order = np.argsort(-score)
    picks = []
    for k in order:
        if score[k] <= 0 or len(picks) == topk:
            break
        if all(np.hypot(*(cand[k] - cand[j])) > min_sep for j in picks):
            picks.append(k)
    return [((float(cand[k, 0]), float(cand[k, 1])), float(score[k])) for k in picks]


def _ray_samples(vp, phi, h, w, start_frac=0.12):
    """Points along the ray from vp at angle phi (radians, image coords, downward), inside the image."""
    dx, dy = np.cos(phi), np.sin(phi)
    # distance to leave the image
    tmax = []
    if dy > 1e-6:
        tmax.append((h - 1 - vp[1]) / dy)
    if dx > 1e-6:
        tmax.append((w - 1 - vp[0]) / dx)
    if dx < -1e-6:
        tmax.append(-vp[0] / dx)
    T = min(tmax) if tmax else 0
    t0 = start_frac * (h - vp[1])
    if T - t0 < 20:
        return None
    t = np.arange(t0, T, 1.0)
    return vp[0] + t * dx, vp[1] + t * dy, dx, dy


_CACHE = {}


def _image_arrays(img_bgr):
    """Gradients and Lab colour of one image, computed once and reused for every candidate point."""
    key = (id(img_bgr), img_bgr.shape, int(img_bgr[::37, ::41].sum()))
    if key not in _CACHE:
        _CACHE.clear()
        gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.4).astype(np.float32)
        _CACHE[key] = (cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
                       cv2.cvtColor(cv2.GaussianBlur(img_bgr, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32))
    return _CACHE[key]


def ray_scores(img_bgr, edge_mask, vp, phis, side_px=8):
    """Edge support and colour contrast for every candidate ray."""
    h, w = edge_mask.shape
    gxi, gyi, lab = _image_arrays(img_bgr)
    near = cv2.dilate(edge_mask.astype(np.uint8), np.ones((5, 5), np.uint8))     # within 2 px
    sup, con = np.zeros(len(phis)), np.zeros(len(phis))
    for i, phi in enumerate(phis):
        r = _ray_samples(vp, phi, h, w)
        if r is None:
            continue
        x, y, dx, dy = r
        xi, yi = np.clip(x.round().astype(int), 0, w - 1), np.clip(y.round().astype(int), 0, h - 1)
        on = near[yi, xi] > 0
        # gradient direction perpendicular to the ray -> |cos(grad, ray)| small
        g = np.stack([gxi[yi, xi], gyi[yi, xi]], 1)
        gn = np.linalg.norm(g, axis=1) + 1e-6
        perp = np.abs(g @ (dx, dy)) / gn < 0.5
        sup[i] = np.mean(on & perp)
        # colour contrast between strips on the two sides of the ray
        nx, ny = -dy, dx
        a = lab[np.clip((y + side_px * ny).round().astype(int), 0, h - 1), np.clip((x + side_px * nx).round().astype(int), 0, w - 1)]
        b = lab[np.clip((y - side_px * ny).round().astype(int), 0, h - 1), np.clip((x - side_px * nx).round().astype(int), 0, w - 1)]
        con[i] = np.linalg.norm(a.mean(0) - b.mean(0)) / 100.0
    return sup, con


W_REG = 2.0       # weight of the road-surface colour-uniformity term


def _bottom_x(vp, phi, h):
    """Where the ray meets the bottom row (inf if it leaves through a side first is fine: use the line)."""
    dy = np.sin(phi)
    return vp[0] + (h - 1 - vp[1]) * np.cos(phi) / max(dy, 1e-6)


def wedge_stats(img_bgr, vp, phis):
    """Per-angle-bin colour sums of the ground below the vanishing point, for fast wedge statistics.

    Returns cumulative (count, sum, sum of squares) over the angle bins, so the
    colour spread of any wedge between two rays is a difference of two entries.
    """
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float64) / 100.0
    ys, xs = np.mgrid[0:h, 0:w]
    y0 = vp[1] + 0.25 * (h - vp[1])                   # the near road, not the far point
    m = ys >= y0
    ang = np.degrees(np.arctan2(ys[m] - vp[1], xs[m] - vp[0]))
    edges = np.degrees(phis)
    b = np.clip(np.searchsorted(edges, ang), 0, len(edges))
    f = lab[m]
    nb = len(edges) + 1
    cnt = np.bincount(b, minlength=nb).astype(np.float64)
    s1 = np.stack([np.bincount(b, f[:, c], minlength=nb) for c in range(3)], 1)
    s2 = np.stack([np.bincount(b, f[:, c] ** 2, minlength=nb) for c in range(3)], 1)
    z = lambda a: np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)])
    return z(cnt), z(s1), z(s2)


def wedge_spread(stats, i, j):
    """Colour standard deviation (summed over L, a, b) of pixels between ray i and ray j (i < j)."""
    C, S1, S2 = stats
    n = C[j + 1] - C[i + 1]
    if n < 50:
        return 1.0
    mu = (S1[j + 1] - S1[i + 1]) / n
    var = (S2[j + 1] - S2[i + 1]) / n - mu ** 2
    return float(np.sqrt(np.maximum(var, 0)).sum())


def best_pair(vp, phis, score, h, w, min_gap_deg=12, stats=None, w_reg=0.0, center_tol=0.0):
    """Best (right ray, left ray) whose wedge contains the bottom-centre of the image.

    Returns (score, i_right, j_left) or None.
    """
    deg = np.degrees(phis)
    bx = np.array([_bottom_x(vp, p, h) for p in phis])
    # the camera is on the road: the wedge must cover the bottom centre, give or take center_tol x width
    R = np.where(bx > w / 2 - center_tol * w)[0]
    Lf = np.where(bx < w / 2 + center_tol * w)[0]
    if not len(R) or not len(Lf):
        return None
    S = score[R][:, None] + score[Lf][None, :]
    ok = ((deg[Lf][None, :] - deg[R][:, None]) >= min_gap_deg) & (bx[R][:, None] > bx[Lf][None, :])
    if stats is not None and w_reg:
        C, S1, S2 = stats
        I, J = R[:, None], Lf[None, :]
        n = C[J + 1] - C[I + 1]
        mu = (S1[J + 1] - S1[I + 1]) / np.maximum(n, 1)[..., None]
        var = (S2[J + 1] - S2[I + 1]) / np.maximum(n, 1)[..., None] - mu ** 2
        spread = np.sqrt(np.maximum(var, 0)).sum(-1)
        spread = np.where(n < 50, 1.0, spread)
        S = S - w_reg * spread
    S = np.where(ok, S, -np.inf)
    k = np.unravel_index(np.argmax(S), S.shape)
    if not np.isfinite(S[k]):
        return None
    return float(S[k]), int(R[k[0]]), int(Lf[k[1]])


def road_model(img_bgr, edge_mask, w_con=1.0, topk=5, w_reg=W_REG, seg_top=0.30, low_pow=0.0, clutter_max=1.0,
               use_ground=0, center_tol=0.0, **_):
    """Fit the road: vanishing point + left and right road-edge rays.

    The top-k vanishing-point candidates are each tried; the one whose best
    pair of edge rays scores highest wins (point and edges are fit together).
    low_pow:     segments lower in the photo (on the ground) get more vote, weight (y/h)^low_pow
    clutter_max: segments in dense edge clutter (tree crowns, bushes) are dropped if the
                 local edge density along them is above this
    use_ground:  only segments on the ground (k-means ground mask, see ground_mask) vote for
                 the vanishing point, so tree crowns and sky cannot pull it off the road
    center_tol:  how far (fraction of width) the camera may be off the road's centre
    """
    h, w = edge_mask.shape
    segs = hough_segments(edge_mask, seg_top, 30, 40, 10)
    if len(segs):
        a = seg_angle(segs)
        segs = segs[(a >= 12) & (a <= 85)]           # no horizontals (snow ripples), no verticals (trunks, posts)
    if len(segs) and clutter_max < 1.0:
        dens = cv2.blur(edge_mask.astype(np.float32), (31, 31))
        keep = []
        for x1, y1, x2, y2 in segs:
            n = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
            xs = np.linspace(x1, x2, n).astype(int).clip(0, w - 1)
            ys = np.linspace(y1, y2, n).astype(int).clip(0, h - 1)
            keep.append(dens[ys, xs].mean() <= clutter_max)
        segs = segs[np.array(keep, bool)]
    if len(segs) and use_ground:
        gm = cv2.dilate(_ground(img_bgr).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        keep = []
        for x1, y1, x2, y2 in segs:
            xs = np.linspace(x1, x2, 20).astype(int).clip(0, w - 1)
            ys = np.linspace(y1, y2, 20).astype(int).clip(0, h - 1)
            keep.append(gm[ys, xs].mean() >= 0.8)
        segs = segs[np.array(keep, bool)]
    out = {"segments": segs, "vp": None, "left": None, "right": None}
    wts = None
    if len(segs) and low_pow:
        wts = (((segs[:, 1] + segs[:, 3]) / 2) / h) ** low_pow
    cands = vanishing_point(segs, h, w, topk=topk, weights=wts) if len(segs) >= 2 else []
    if isinstance(cands, tuple):
        cands = [cands]
    phis = np.radians(np.arange(5, 176, 1.0))
    best = None
    for vp, _ in cands:
        sup, con = ray_scores(img_bgr, edge_mask, vp, phis)
        score = sup + w_con * con
        stats = wedge_stats(img_bgr, vp, phis) if w_reg else None
        bp = best_pair(vp, phis, score, h, w, stats=stats, w_reg=w_reg, center_tol=center_tol)
        if bp is not None and (best is None or bp[0] > best[0]):
            best = (bp[0], vp, bp[1], bp[2], sup, con)
    if best is None:
        return out
    _, vp, i, j, sup, con = best
    out["vp"] = vp
    for side, k in (("right", i), ("left", j)):
        p = phis[k]
        out[side] = (vp[0], vp[1], vp[0] + 1000 * np.cos(p), vp[1] + 1000 * np.sin(p))
    out["ray_scores"] = (np.degrees(phis), sup, con)
    return out


# ---------------------------------------------------------------- scoring
def boundary_error(pred, gt, vp_gt, h, w):
    """Mean horizontal distance (fraction of image width) over the lower road rows.

    Rows: from a quarter of the way between the true vanishing point and the
    bottom, down to the bottom. Rows where the true edge is far outside the
    image are not used. A missing prediction counts as error 1.0.
    """
    if gt is None:
        return None
    y0 = vp_gt[1] + 0.25 * (h - vp_gt[1])
    ys = np.arange(int(y0), h)
    xg = line_x_at(gt, ys)
    keep = (xg > -0.25 * w) & (xg < 1.25 * w)
    if pred is None or not keep.any():
        return 1.0
    xp = line_x_at(pred, ys[keep])
    d = np.minimum(np.abs(xp - xg[keep]), w)
    return float(np.nanmean(d) / w)


# ---------------------------------------------------------------- ground mask (upgrade)
def ground_mask(img_bgr, k=5, bottom_frac=0.15, share=0.10, seed=0):
    """Pixels that belong to the ground (road, snow, verge), found by k-means segmentation.

    Features per pixel: Lab colour (blurred), local texture (std of gray in a 9x9 window)
    and height in the photo. k-means groups the pixels into k regions; a region is ground
    if it covers at least `share` of the bottom `bottom_frac` of the photo. Tree crowns,
    trunks and sky do not reach the bottom rows, so they drop out. The mask keeps only
    the connected parts that touch the bottom rows.
    """
    h, w = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = np.sqrt(np.maximum(cv2.blur(g * g, (5, 5)) - cv2.blur(g, (5, 5)) ** 2, 0))
    yy = np.repeat(np.arange(sh, dtype=np.float32)[:, None], sw, 1) / sh
    feat = np.concatenate([lab / np.array([2.55, 1, 1], np.float32), tex[..., None] * 1.5, yy[..., None] * 40], -1)
    X = feat.reshape(-1, feat.shape[-1])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(seed)
    _, lbl, _ = cv2.kmeans(X, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(sh, sw)
    bot = lbl[int((1 - bottom_frac) * sh):]
    ground_ids = [c for c in range(k) if (bot == c).mean() >= share]
    m = np.isin(lbl, ground_ids).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, cc = cv2.connectedComponents(m)
    keep = set(np.unique(cc[-2:])) - {0}
    m = np.isin(cc, list(keep)).astype(np.uint8)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0


_GCACHE = {}


def _ground(img_bgr):
    key = (img_bgr.shape, int(img_bgr[::37, ::41].sum()), int(img_bgr[5::29, 3::31].sum()))
    if key not in _GCACHE:
        if len(_GCACHE) > 64:
            _GCACHE.clear()
        _GCACHE[key] = ground_mask(img_bgr)
    return _GCACHE[key]

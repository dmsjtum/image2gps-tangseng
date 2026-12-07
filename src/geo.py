"""Local metric frame, walkway node set, posterior decoders, metrics and the paired block bootstrap.

numpy only, so it can be checked without a GPU. Coordinates: x east, y north, metres,
origin LAT0/LON0 (same frame as coverage.npz / proj.json).
"""
import numpy as np

LAT0, LON0, MY = 39.9516, -75.1915, 111195.0
MX = MY * np.cos(np.deg2rad(LAT0))


def to_xy(latlon):
    ll = np.asarray(latlon, dtype=np.float64)
    return np.stack([(ll[:, 1] - LON0) * MX, (ll[:, 0] - LAT0) * MY], 1)


def to_latlon(xy):
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([LAT0 + xy[:, 1] / MY, LON0 + xy[:, 0] / MX], 1)


def nearest_dist(A, B, chunk=1024):
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        d = np.sqrt(((A[i:i + chunk, None, :] - B[None, :, :]) ** 2).sum(-1))
        out[i:i + chunk] = d.min(1)
    return out


def build_nodes(osm_xy, fit_xy, grid=5.0, radius=12.0, dedup=3.0, grid_only=False):
    """OSM walkway samples (greedy 3 m de-dup) + grid points within `radius` of a fitting photo,
    grid points closer than `dedup` to a kept OSM node dropped. Uses fitting-set positions only.
    Grid 5 m / radius 12 m / de-dup 3 m are the values fixed in the task book.
    grid_only=True: the grid points alone (no OSM samples), for the attribution run d_grid."""
    lo = np.floor((fit_xy.min(0) - radius) / grid) * grid
    hi = np.ceil((fit_xy.max(0) + radius) / grid) * grid
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, grid), np.arange(lo[1], hi[1] + 1e-9, grid))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    G = G[nearest_dist(G, fit_xy) <= radius]
    if grid_only:
        return G, 0, len(G)
    kept = []
    for p in np.asarray(osm_xy, dtype=np.float64):
        if not kept or np.sqrt(((np.asarray(kept) - p) ** 2).sum(1)).min() > dedup:
            kept.append(p)
    osm = np.asarray(kept)
    G = G[nearest_dist(G, osm) > dedup]
    return np.concatenate([osm, G]), len(osm), len(G)


# ---------------------------------------------------------------- decoders
def _support(P, C):
    """Weighted mean of a discrete distribution; C is (M,2) shared or (B,M,2) per row."""
    return P @ C if C.ndim == 2 else np.einsum('bm,bmd->bd', P, C)


def post_mean(P, C):
    return _support(P, C) / P.sum(1, keepdims=True)


def post_argmax(P, C):
    i = P.argmax(1)
    return C[i] if C.ndim == 2 else C[np.arange(len(P)), i]


def geomedian(P, C, k=64, iters=500, tol=1e-3, half_rule=True, per_row=True):
    """Weighted geometric median of the k most probable support points (weights renormalised).
    If one of them carries weight >= 1/2 it is the median and is returned directly (half_rule).
    Otherwise Weiszfeld iterations from the full posterior mean, at most `iters`; when the iterate sits on a
    support point the Vardi-Zhang step is used. per_row=True: a row stops once its own step is < tol metres,
    so a row's result does not depend on the other rows in the batch. per_row=False (round 1): all rows
    iterate until the largest step is < tol. Round-1 version: geomedian_r1 (50 iterations, no half rule)."""
    P = np.asarray(P, dtype=np.float64)
    k = min(k, P.shape[1])
    idx = np.argpartition(-P, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(P, idx, 1)
    w = w / w.sum(1, keepdims=True)
    X = C[idx] if C.ndim == 2 else np.take_along_axis(C, idx[..., None], 1)
    y = post_mean(P, C)
    big = (w.max(1) >= 0.5) if half_rule else np.zeros(len(P), bool)
    act = np.flatnonzero(~big)
    for _ in range(iters):
        if not len(act):
            break
        Xa, wa, ya = X[act], w[act], y[act]
        diff = Xa - ya[:, None, :]
        d = np.sqrt((diff ** 2).sum(-1))
        on = d < 1e-9
        inv = np.where(on, 0.0, wa / np.where(on, 1.0, d))
        T = (inv[..., None] * Xa).sum(1) / inv.sum(1, keepdims=True)
        r = np.sqrt(((inv[..., None] * diff).sum(1) ** 2).sum(1))
        eta = (wa * on).sum(1)
        lam = np.where(eta > 0, np.minimum(1.0, eta / np.maximum(r, 1e-300)), 0.0)
        y_new = (1.0 - lam)[:, None] * T + lam[:, None] * ya
        step = np.abs(y_new - ya).max(1)
        y[act] = y_new
        if per_row:
            act = act[step >= tol]
        elif step.max() < tol:
            break
    if big.any():
        y[big] = X[big, w[big].argmax(1)]
    return y


def geomedian_r1(P, C):
    """Exactly the round-1 decoder: top-64, at most 50 Weiszfeld iterations, no half rule."""
    return geomedian(P, C, k=64, iters=50, tol=1e-7, half_rule=False, per_row=False)


def expected_dist(P, C, xhat):
    """Posterior self-reported error E_p ||c - xhat|| over the full support."""
    D = np.sqrt(((C[None] - xhat[:, None, :]) ** 2).sum(-1)) if C.ndim == 2 else \
        np.sqrt(((C - xhat[:, None, :]) ** 2).sum(-1))
    return (P * D).sum(1) / P.sum(1)


# ---------------------------------------------------------------- metrics
def shrink_slopes(pred_xy, true_xy):
    """OLS slope of prediction on truth per axis (1 = no shrinkage toward the centre)."""
    out = []
    for j in range(2):
        t = true_xy[:, j] - true_xy[:, j].mean()
        p = pred_xy[:, j] - pred_xy[:, j].mean()
        out.append(float((t * p).sum() / (t * t).sum()))
    return {'slope_ew': out[0], 'slope_ns': out[1]}


def _avg_rank(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind='mergesort')
    s = a[order]
    new = np.r_[True, s[1:] != s[:-1]]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(a)]
    r = np.empty(len(a))
    r[order] = ((starts + ends - 1) / 2.0 + 1.0)[np.cumsum(new) - 1]
    return r


def spearman(a, b):
    return float(np.corrcoef(_avg_rank(a), _avg_rank(b))[0, 1])


# ---------------------------------------------------------------- paired block bootstrap
def block_ids(true_xy, size=20.0):
    keys = np.floor(np.asarray(true_xy) / size).astype(np.int64)
    return np.unique(keys, axis=0, return_inverse=True)[1].ravel()


def cell_ids(group_ids):
    """Integer block ids from the dataset's own split cells (val.csv group_id, 20 m grid of the split)."""
    return np.unique(np.asarray(group_ids), return_inverse=True)[1].ravel()


def paired_block_bootstrap(diff, blocks, n_boot=2000, seed=1205):
    """Resample 20 m blocks with replacement; statistic = mean per-image difference."""
    diff = np.asarray(diff, dtype=np.float64)
    nb = int(blocks.max()) + 1
    s = np.bincount(blocks, weights=diff, minlength=nb)
    c = np.bincount(blocks, minlength=nb).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, nb, size=(n_boot, nb))
    stats = s[draws].sum(1) / c[draws].sum(1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {'diff_mean_m': float(diff.mean()), 'ci95_lo_m': float(lo), 'ci95_hi_m': float(hi),
            'n_blocks': nb, 'n_boot': int(n_boot)}

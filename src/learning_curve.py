"""Learning curve (coordinator add-on after phase 3): error vs number of training photos for the selected group.

Rows: the lc_<g>_f<pct>_s<seed> runs (25/50/75 % of the train.csv shooting points, seeds 42 and 1; run_round2.py
--frac) and the phase-3 runs on all of train.csv (100 %, seeds 42, 1, 2). Metric for every row: 16th-epoch EMA model,
converged geometric median, T = 1 (the pre-registered main caliber), mean error on val clean and the mean over the
5 synthetic shifts. Val is the same for every row.
Doubling estimate: least-squares fit err = a + b log2(n_train) over all rows; b = change per doubling of the training
photos. 95 % interval: 2,000 bootstrap resamples of the 15 val dataset cells (images) and, within each fraction, of
the seeds. Same-distribution extrapolation only.
Outputs: learning_curve.csv (frac, n_points, n_train, seed, clean, shift_avg), learning_curve.png,
learning_curve_fit.json.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo

SHIFTS = ['night', 'dusk', 'fog', 'blur_jpeg', 'overcast']
SETS = ['clean'] + SHIFTS


def softmax(z):
    a = z.astype(np.float64)
    a -= a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lc', type=Path, nargs='+', required=True, help='dirs with lc_<g>_f<pct>_s<seed>.npz/.json')
    ap.add_argument('--r2', type=Path, required=True, help='phase-3 runs (<g>_s<seed>.npz, meta.npz)')
    ap.add_argument('--group', required=True)
    ap.add_argument('--common', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='dir for learning_curve.csv/.png/_fit.json')
    A = ap.parse_args()
    sys.path.append(str(A.common))
    from common import distances

    meta = np.load(A.r2 / 'meta.npz')
    val_ll = meta['val_ll']
    cells = geo.cell_ids(meta['val_group'])
    rows, E = [], []          # E[i][set] = per-image errors of row i
    n_points_total = None
    for d in A.lc:
        for jp in sorted(d.glob(f'lc_{A.group}_f*_s*.json')):
            info = json.loads(jp.read_text())
            z = np.load(jp.with_suffix('.npz'))
            err = {s: distances(geo.to_latlon(geo.geomedian(softmax(z[f'ema_{s}']), z['nodes'])), val_ll) for s in SETS}
            chk = max(abs(err['clean'].mean() - info['clean']),
                      abs(np.mean([err[s].mean() for s in SHIFTS]) - info['shift_avg']))
            assert chk < 0.05, (jp.name, chk)      # float16 logits vs the VM's float32 outputs
            rows.append({'frac': info['frac'], 'n_points': info['n_points'], 'n_train': info['n_train'],
                         'seed': info['seed']})
            E.append(err)
            n_points_total = info['n_points_total']
    for s in (42, 1, 2):
        p = A.r2 / f'{A.group}_s{s}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        C = meta['nodes_train']
        err = {k: distances(geo.to_latlon(geo.geomedian(softmax(z[f'ema_{k}']), C)), val_ll) for k in SETS}
        rows.append({'frac': 1.0, 'n_points': n_points_total,
                     'n_train': json.loads(p.with_suffix('.json').read_text())['n_fit'], 'seed': s})
        E.append(err)
    for r, e in zip(rows, E):
        r['clean'] = float(e['clean'].mean())
        r['shift_avg'] = float(np.mean([e[s].mean() for s in SHIFTS]))
    order = sorted(range(len(rows)), key=lambda i: (rows[i]['frac'], rows[i]['seed']))
    rows, E = [rows[i] for i in order], [E[i] for i in order]
    A.out.mkdir(parents=True, exist_ok=True)
    with open(A.out / 'learning_curve.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['frac', 'n_points', 'n_train', 'seed', 'clean', 'shift_avg'])
        w.writeheader()
        for r in rows:
            w.writerow({**r, 'clean': f"{r['clean']:.3f}", 'shift_avg': f"{r['shift_avg']:.3f}"})

    # fit err = a + b log2(n_train); bootstrap over val cells and, within each fraction, seeds
    x = np.log2([r['n_train'] for r in rows])
    fracs = sorted(set(r['frac'] for r in rows))
    by_frac = {fr: [i for i, r in enumerate(rows) if r['frac'] == fr] for fr in fracs}
    uc = np.unique(cells)
    idx_by_cell = [np.flatnonzero(cells == c) for c in uc]

    def slope(y, xs):
        X = np.stack([np.ones_like(xs), xs], 1)
        return np.linalg.lstsq(X, y, rcond=None)[0]

    def metric(e, key):
        return e['clean'] if key == 'clean' else np.mean([e[s] for s in SHIFTS], 0)

    fit = {'n_rows': len(rows), 'fractions': fracs, 'n_val_cells': int(len(uc))}
    rng = np.random.default_rng(1205)
    for key in ('clean', 'shift_avg'):
        per_img = np.stack([metric(e, key) for e in E])            # rows x images
        a, b = slope(per_img.mean(1), x)
        bs = []
        for _ in range(2000):
            img = np.concatenate([idx_by_cell[k] for k in rng.integers(0, len(uc), len(uc))])
            pick = np.concatenate([rng.choice(by_frac[fr], len(by_frac[fr])) for fr in fracs])
            bs.append(slope(per_img[pick][:, img].mean(1), x[pick])[1])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        means = {str(fr): float(np.mean([rows[i][key] for i in by_frac[fr]])) for fr in fracs}
        fit[key] = {'intercept': float(a), 'per_doubling_m': float(b), 'per_doubling_ci95': [float(lo), float(hi)],
                    'mean_by_frac': means}
    (A.out / 'learning_curve_fit.json').write_text(json.dumps(fit, indent=1))
    print(json.dumps(fit, indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    col = {'clean': '#2f5d8a', 'shift_avg': '#b8402a'}
    lab = {'clean': 'val clean', 'shift_avg': 'val, mean of 5 synthetic shifts'}
    xs = np.array([r['n_train'] for r in rows])
    grid = np.linspace(np.log2(xs.min()) - 0.1, np.log2(xs.max()) + 0.1, 50)
    for key in ('clean', 'shift_avg'):
        ys = np.array([r[key] for r in rows])
        ax.scatter(xs, ys, s=14, color=col[key], alpha=0.55, linewidths=0)
        mx = [np.mean(xs[by_frac[fr]]) for fr in fracs]
        my = [np.mean(ys[by_frac[fr]]) for fr in fracs]
        ax.plot(mx, my, 'o', color=col[key], ms=5, label=lab[key])
        f = fit[key]
        ax.plot(2 ** grid, f['intercept'] + f['per_doubling_m'] * grid, '-', color=col[key], lw=1.2, alpha=0.8)
    ax.set_xscale('log', base=2)
    ax.set_xticks([int(round(np.mean(xs[by_frac[fr]]))) for fr in fracs])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.set_xlabel('training photos (log scale; subsets drawn by shooting point)')
    ax.set_ylabel('mean error (m)')
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(A.out / 'learning_curve.png')
    print('wrote', A.out / 'learning_curve.csv', A.out / 'learning_curve.png')


if __name__ == '__main__':
    main()

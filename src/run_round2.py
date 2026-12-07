"""Round 2: multi-seed runs and the full-data retrain. Same recipe as run_screen.py (16 epochs, EMA 0.99).

--fit train (default): groups x seeds on train.csv. Saves per run (in --out):
  <g>_s<seed>.npz : EMA logits (posterior heads; minus row max, float16) or EMA metric outputs (regression)
                    on val clean, the 5 shifts and buffer clean; raw (non-EMA) logits on val sets for e and f
  <g>_s<seed>.json: config, per-epoch curve, timings.     EMA weights of --save-weights groups -> --weights
--fit all: train + val + buffer (1,989 photos) with nodes_all; saves EMA weights only (no evaluation).
--frac F < 1 (learning curve, with --fit train): train on a random share F of the train.csv shooting points;
  points are drawn from a permutation
  seeded by the run seed, so for one seed the 25 % set is inside the 50 % set and so on. Nodes are rebuilt from the
  subset's photos by the section-1 rule. Saves lc_<g>_f<pct>_s<seed>.npz (EMA logits, nodes) and .json (metrics).
  A shooting point here: photos of one camera that are pairwise <= 90 s and <= 5 m apart (see shooting_points).
Last log line: R2DONE.
"""
import argparse, copy, json, os, random, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# group -> (backbone, head, augmentation, node set used for --fit train)
GROUPS = {
    'b': ('resnet18', 'reg_m', 'light', 'train'),
    'd': ('resnet18', 'post_es', 'light', 'train'),
    'd_grid': ('resnet18', 'post_es', 'light', 'train_grid'),
    'e': ('convnext_tiny', 'post_es', 'light', 'train'),
    'f': ('convnext_tiny', 'post_es', 'strong', 'train'),
    'g': ('convnext_tiny', 'reg_m', 'strong', 'train'),
    'effv2s': ('efficientnet_v2_s', 'post_es', 'strong', 'train'),   # backbone comparison (TASK_backbone_1205.md):
    'dinov2s': ('dinov2_vits14', 'post_es', 'strong', 'train'),      # f with only the backbone (and its LR) changed
}
RAW_LOGITS = ('e', 'f')          # also keep non-EMA logits (C3 decoder table)
EMA_DECAY, LR_DROP_EPOCHS, LR_DROP, BATCH, CLIP = 0.99, (8, 12), 0.3, 32, 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path('/content/repo'))
    ap.add_argument('--prep', type=Path, default=Path('/content/prep'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=Path('/content/r2_weights'))
    ap.add_argument('--groups', default='b,d,d_grid,e,f,g')
    ap.add_argument('--seeds', default='42,1,2')
    ap.add_argument('--save-weights', default='e,f')
    ap.add_argument('--fit', choices=['train', 'all'], default='train')
    ap.add_argument('--epochs', type=int, default=16)
    ap.add_argument('--smoke', action='store_true', help='96 fitting / 40 val / 40 buffer images, 1 epoch')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument('--frac', type=float, default=1.0, help='learning curve: share of train.csv shooting points')
    A = ap.parse_args()
    assert A.frac == 1.0 or A.fit == 'train'
    sys.path.append(str(A.repo / 'project_a'))   # after ours: the teammate also has a summarize.py
    from common import read_rows, labels, distances
    import geo
    import train_lib as tl

    t_start = time.time()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    A.out.mkdir(parents=True, exist_ok=True)
    A.weights.mkdir(parents=True, exist_ok=True)
    ds = A.repo / 'dataset'
    rows = {s: read_rows(ds / f'{s}.csv') for s in ('train', 'val', 'buffer')}
    ld = lambda name: torch.from_numpy(np.load(A.prep / f'{name}.npy'))
    sub = {s: np.arange(len(rows[s])) for s in rows}
    if A.smoke:
        sub = {s: np.linspace(0, len(rows[s]) - 1, 96 if s == 'train' else 40).astype(int) for s in rows}
        A.epochs = 1
    pick = lambda s, t: t[sub[s]].contiguous()
    rows = {s: [rows[s][i] for i in sub[s]] for s in rows}
    if A.fit == 'train':
        fit_sets = ['train']
    else:
        fit_sets = ['train', 'val', 'buffer']
    X224 = torch.cat([pick(s, ld(f'{s}224')) for s in fit_sets])
    X256 = torch.cat([pick(s, ld(f'{s}256')) for s in fit_sets])
    fit_ll = np.concatenate([labels(rows[s]) for s in fit_sets])
    fit_xy = geo.to_xy(fit_ll)
    EV = {}
    if A.fit == 'train':
        EV = {'clean': pick('val', ld('val224')), 'buffer': pick('buffer', ld('buffer224'))}
        EV.update({s: pick('val', ld(f'shift_{s}')) for s in tl.SHIFTS})
    va_ll = labels(rows['val'])
    mu_m, s_iso = fit_xy.mean(0), float(np.sqrt(fit_xy.var(0).mean()))
    node_sets = {k: np.load(A.prep / f'nodes_{k}.npy') for k in ('train', 'train_grid', 'all')}
    pts = shooting_points(rows['train'], geo.to_xy(labels(rows['train']))) if A.frac < 1 else None
    if pts is not None:
        print('POINTS', json.dumps({'n_photos': len(pts), 'n_points': int(pts.max() + 1)}), flush=True)
    print('ENV', json.dumps({'fit': A.fit, 'n_fit': len(fit_xy), 'gpu': torch.cuda.get_device_name(0),
                             'torch': torch.__version__, 'iso_scale_m': s_iso, 'workers': A.workers,
                             'n_nodes': {k: len(v) for k, v in node_sets.items()}, 'epochs': A.epochs}), flush=True)
    if A.fit == 'train':   # everything the analysis needs besides the per-run outputs
        col = lambda s, k: np.array([r[k] for r in rows[s]])
        np.savez(A.out / 'meta.npz', val_ll=va_ll, buffer_ll=labels(rows['buffer']), shifts=np.array(tl.SHIFTS),
                 val_group=col('val', 'group_id'), buffer_group=col('buffer', 'group_id'),
                 val_id=col('val', 'image_id'), buffer_id=col('buffer', 'image_id'),
                 **{f'nodes_{k}': v for k, v in node_sets.items()})

    def run(g, seed):
        arch, head, aug_kind, nodes_key = GROUPS[g]
        nodes = node_sets['all' if A.fit == 'all' else nodes_key]
        sel, lc, tag_run = None, {}, f'{g}_s{seed}'
        fxy, mu_r, s_r = fit_xy, mu_m, s_iso
        if A.frac < 1:   # learning curve: a seeded share of the shooting points, nodes rebuilt from those photos
            perm = np.random.default_rng(seed).permutation(int(pts.max() + 1))
            keep = perm[:int(round(A.frac * len(perm)))]
            sel = np.flatnonzero(np.isin(pts, keep))
            fxy = fit_xy[sel]
            mu_r, s_r = fxy.mean(0), float(np.sqrt(fxy.var(0).mean()))
            nodes = geo.build_nodes(np.load(HERE / 'osm_walk_S.npy'), fxy, grid_only=nodes_key == 'train_grid')[0]
            lc = {'frac': A.frac, 'n_points': int(len(keep)), 'n_points_total': int(len(perm)), 'n_train': int(len(sel))}
            tag_run = f'lc_{g}_f{round(100 * A.frac)}_s{seed}'
            print('LC', tag_run, json.dumps({**lc, 'n_nodes': int(len(nodes))}), flush=True)
        is_post = head.startswith('post')
        C = torch.tensor(nodes, dtype=torch.float32, device=dev)
        Dn = torch.cdist(C, C, compute_mode='donot_use_mm_for_euclid_dist')
        tgt = torch.tensor(fxy if is_post else (fxy - mu_r) / s_r, dtype=torch.float32, device=dev)
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        net = tl.Net(arch, len(nodes) if is_post else 2).to(dev)
        groups, wd = tl.param_groups(net)
        opt = torch.optim.AdamW(groups, weight_decay=wd)
        ema = copy.deepcopy(net).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        loss_fn = tl.make_loss(head, tgt, C, Dn, s_r)
        src, aug = (X224, tl.LightAug()) if aug_kind == 'light' else (X256, tl.StrongAug())
        if sel is not None:
            src = src[torch.from_numpy(sel)].contiguous()
        loader = DataLoader(tl.AugDataset(src, aug), batch_size=BATCH, shuffle=True, num_workers=A.workers,
                            pin_memory=True, persistent_workers=A.workers > 0, worker_init_fn=tl.worker_init,
                            generator=torch.Generator().manual_seed(seed))

        def val_mean(m):
            if A.fit == 'all':
                return float('nan')
            o = tl.forward_all(m, EV['clean'], dev)
            xy = geo.geomedian(torch.softmax(o, 1).numpy(), nodes) if is_post else mu_r + o.numpy() * s_r
            return float(distances(geo.to_latlon(xy), va_ll).mean())

        hist, t0g = [], time.time()
        for ep in range(1, A.epochs + 1):
            net.train()
            if arch == 'resnet18':
                for m in net.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.eval()
            t0, tot, n = time.time(), 0.0, 0
            for x, idx in loader:
                x, idx = x.to(dev, non_blocking=True), idx.to(dev, non_blocking=True)
                loss = loss_fn(net(x), idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
                opt.step()
                tl.ema_update(ema, net, EMA_DECAY)
                tot += loss.item() * len(x)
                n += len(x)
            torch.cuda.synchronize()
            h = {'epoch': ep, 'loss': tot / n, 'train_seconds': time.time() - t0, 'val_ema_m': val_mean(ema)}
            hist.append(h)
            print(f"[{tag_run}] ep {ep}/{A.epochs} loss {h['loss']:.4f} val-ema(gm) {h['val_ema_m']:.1f} m "
                  f"({h['train_seconds']:.1f}s, total {(time.time() - t_start) / 60:.1f} min)", flush=True)
            if ep in LR_DROP_EPOCHS:
                for gr in opt.param_groups:
                    gr['lr'] *= LR_DROP
        del loader
        info = {'group': g, 'seed': seed, 'arch': arch, 'head': head, 'aug': aug_kind, 'fit': A.fit,
                'nodes': 'all' if A.fit == 'all' else nodes_key, 'n_nodes': int(len(nodes)), 'n_fit': int(len(fxy)),
                'iso_scale_m': s_r, 'mu_m': mu_r.tolist(), 'train_seconds': sum(h['train_seconds'] for h in hist),
                'history': hist, **lc}
        if A.fit == 'train':
            arrs = {'nodes': nodes} if lc else {}
            for tag, m in (('ema', ema), ('raw', net)):
                if tag == 'raw' and (g not in RAW_LOGITS or lc):
                    continue
                for s, X in EV.items():
                    if tag == 'raw' and s == 'buffer':
                        continue
                    o = tl.forward_all(m, X, dev)
                    if is_post:
                        arrs[f'{tag}_{s}'] = (o - o.max(1, keepdim=True).values).numpy().astype(np.float16)
                    else:
                        arrs[f'{tag}_{s}'] = mu_r + o.numpy() * s_r
                    if lc and s != 'buffer':   # learning curve: EMA, converged geometric median, T = 1 (main caliber)
                        xy = geo.geomedian(torch.softmax(o.double(), 1).numpy(), nodes) if is_post else arrs[f'{tag}_{s}']
                        info[f'err_{s}'] = float(distances(geo.to_latlon(xy), va_ll).mean())
            np.savez_compressed(A.out / f'{tag_run}.npz', **arrs)
            info['val_ema_final_gm_m'] = hist[-1]['val_ema_m']
            if lc:
                info['clean'] = info['err_clean']
                info['shift_avg'] = float(np.mean([info[f'err_{s}'] for s in tl.SHIFTS]))
        if (g in A.save_weights.split(',') and not lc) or A.fit == 'all':
            torch.save(ema.state_dict(), A.weights / f'{g}_s{seed}_{A.fit}.pt')
        info['wall_seconds'] = time.time() - t0g
        (A.out / f'{tag_run}.json').write_text(json.dumps(info, indent=1))
        print(f"[done {tag_run}] final EMA val {hist[-1]['val_ema_m']:.2f} m | train {info['train_seconds']:.0f}s", flush=True)

    for g in A.groups.split(','):
        for seed in [int(s) for s in A.seeds.split(',')]:
            run(g, seed)
            torch.cuda.empty_cache()
    print(f'R2DONE {(time.time() - t_start) / 60:.1f} min', flush=True)


def shooting_points(rows, xy):
    """Point id per photo. One shooting point = photos of one camera in which every pair is <= 90 s and <= 5 m apart
    (complete linkage), grouped greedily in time order. (Transitive linking chains photos taken while walking into
    one long route, so it is not used.) A photo without a readable time is its own point."""
    t = []
    for r in rows:
        try:
            t.append((datetime.strptime(r['datetime'].strip(), '%Y:%m:%d %H:%M:%S') - datetime(1970, 1, 1)).total_seconds())
        except ValueError:
            t.append(None)
    pid = np.empty(len(rows), dtype=int)
    k, cur = -1, []
    timed = sorted((i for i in range(len(rows)) if t[i] is not None), key=lambda i: (rows[i]['camera'], t[i]))
    for i in timed:
        if (cur and rows[i]['camera'] == rows[cur[0]]['camera'] and t[i] - t[cur[0]] <= 90
                and all(np.sqrt(((xy[i] - xy[j]) ** 2).sum()) <= 5 for j in cur)):
            cur.append(i)
        else:
            k, cur = k + 1, [i]
        pid[i] = k
    for i in range(len(rows)):
        if t[i] is None:
            k += 1
            pid[i] = k
    return pid


if __name__ == '__main__':
    main()

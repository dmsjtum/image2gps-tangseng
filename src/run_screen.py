"""First-round screen of the walkway-posterior method: groups a-g and f+R, seed 42, fixed 16 epochs.

Main number of every group = EMA weights after the last epoch (no epoch picked on val).
Also logged: per-epoch val curves (raw and EMA), the non-EMA final model, the best-val epoch.
Outputs go to --out and are packed into /content/walkgeo_results_<tag>.tar.gz; last log line ALLDONE.
"""
import argparse, copy, csv, json, os, random, shutil, sys, tarfile, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# group -> (backbone, head, augmentation); 'post_best' = better of c/d on clean val (EMA final, geo-median)
GROUPS = {
    'a': ('resnet18', 'reg_tm', 'light'),
    'b': ('resnet18', 'reg_m', 'light'),
    'c': ('resnet18', 'post_ce', 'light'),
    'd': ('resnet18', 'post_es', 'light'),
    'e': ('convnext_tiny', 'post_best', 'light'),
    'f': ('convnext_tiny', 'post_best', 'strong'),
    'g': ('convnext_tiny', 'reg_m', 'strong'),
}
EMA_DECAY, LR_DROP_EPOCHS, LR_DROP, BATCH, CLIP = 0.99, (8, 12), 0.3, 32, 5.0
KNN_K, KNN_TAU, KNN_MIX = 10, 0.1, 0.5   # f+R: 10 neighbours, softmax(cos/0.1), 1:1 mixture (fixed a priori)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path('/content/repo'))
    ap.add_argument('--prep', type=Path, default=Path('/content/prep'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--groups', default='a,b,c,d,e,f,g')
    ap.add_argument('--epochs', type=int, default=16)
    ap.add_argument('--smoke', action='store_true', help='96 train / 40 val images, 1 epoch, whole chain')
    ap.add_argument('--budget-min', type=float, default=45.0, help='skip g, then f+R, past this many minutes')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument('--n-boot', type=int, default=2000)
    A = ap.parse_args()
    sys.path.append(str(A.repo / 'project_a'))   # after ours: teammate also has a summarize.py
    from common import read_rows, labels, distances, metrics   # teammate code
    import geo, summarize
    import train_lib as tl
    SETS = ['clean'] + tl.SHIFTS

    t_start = time.time()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    A.out.mkdir(parents=True, exist_ok=True)
    tag = 'smoke' if A.smoke else 'full'

    # ------------------------------------------------------------ data
    ds = A.repo / 'dataset'
    tr_rows, va_rows = read_rows(ds / 'train.csv'), read_rows(ds / 'val.csv')
    X224 = torch.from_numpy(np.load(A.prep / 'train224.npy'))
    X256 = torch.from_numpy(np.load(A.prep / 'train256.npy'))
    V = {'clean': torch.from_numpy(np.load(A.prep / 'val224.npy'))}
    V.update({s: torch.from_numpy(np.load(A.prep / f'shift_{s}.npy')) for s in tl.SHIFTS})
    nodes = np.load(A.prep / 'nodes.npy')
    tri, vai = np.arange(len(tr_rows)), np.arange(len(va_rows))
    if A.smoke:
        tri = np.linspace(0, len(tr_rows) - 1, 96).astype(int)
        vai = np.linspace(0, len(va_rows) - 1, 40).astype(int)
        A.epochs = 1
    tr_rows, va_rows = [tr_rows[i] for i in tri], [va_rows[i] for i in vai]
    X224, X256 = X224[tri].contiguous(), X256[tri].contiguous()
    V = {k: v[vai].contiguous() for k, v in V.items()}
    tr_ll, va_ll = labels(tr_rows), labels(va_rows)
    tr_xy, va_xy = geo.to_xy(tr_ll), geo.to_xy(va_ll)
    mu_deg, sd_deg = tr_ll.mean(0), tr_ll.std(0)                 # teammate normalisation (fitting set)
    mu_m, s_iso = tr_xy.mean(0), float(np.sqrt(tr_xy.var(0).mean()))  # isotropic metric scale
    targets = {'reg_tm': (tr_ll - mu_deg) / sd_deg, 'reg_m': (tr_xy - mu_m) / s_iso, 'post': tr_xy}
    targets = {k: torch.tensor(v, dtype=torch.float32, device=dev) for k, v in targets.items()}
    C = torch.tensor(nodes, dtype=torch.float32, device=dev)
    Dn = torch.cdist(C, C, compute_mode='donot_use_mm_for_euclid_dist')
    env = {'tag': tag, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'torchvision': __import__('torchvision').__version__, 'cpu_count': os.cpu_count(), 'workers': A.workers,
           'n_train': len(tr_rows), 'n_val': len(va_rows), 'n_nodes': int(len(nodes)), 'epochs': A.epochs,
           'iso_scale_m': s_iso, 'mu_deg': mu_deg.tolist(), 'sd_deg': sd_deg.tolist(), 'budget_min': A.budget_min,
           'modules': {m: sys.modules[m].__file__ for m in ('common', 'training_dataset', 'summarize', 'geo')}}
    print('ENV', json.dumps(env), flush=True)
    for f in ('node_report.json', 'preview_shifts.jpg', 'preview_strong_aug.jpg'):
        shutil.copy(A.prep / f, A.out / f)

    def err(xy):
        return distances(geo.to_latlon(xy), va_ll)

    def decode(head, out):
        o = out.numpy()
        if head == 'reg_tm':
            return {'main': geo.to_xy(mu_deg + o * sd_deg)}
        if head == 'reg_m':
            return {'main': mu_m + o * s_iso}
        P = torch.softmax(out, 1).numpy()
        return {'main': geo.geomedian(P, nodes), 'mean': geo.post_mean(P, nodes),
                'argmax': geo.post_argmax(P, nodes), 'P': P, 'support': nodes}

    def quick(net, head):
        dec = decode(head, tl.forward_all(net, V['clean'], dev))
        return {k: float(err(v).mean()) for k, v in dec.items() if k not in ('P', 'support')}

    def evaluate(dec_fn, model_tag, rows, errs, keep_P=None):
        res = {}
        for s in SETS:
            dec = dec_fn(s)
            e = {k: err(v) for k, v in dec.items() if k not in ('P', 'support')}
            m = metrics(geo.to_latlon(dec['main']), va_ll)
            m.update(geo.shrink_slopes(dec['main'], va_xy))
            self_err = None
            if 'P' in dec:
                m['decoders_mean_m'] = {'geomedian': float(e['main'].mean()), 'mean': float(e['mean'].mean()),
                                        'argmax': float(e['argmax'].mean())}
                self_err = geo.expected_dist(dec['P'], dec['support'], dec['main'])
                m['spearman_selfreport_vs_error'] = geo.spearman(self_err, e['main'])
                if keep_P is not None:
                    keep_P[s] = dec['P']
            res[s] = m
            errs[s] = e['main']
            ll = {k: geo.to_latlon(v) for k, v in dec.items() if k not in ('P', 'support')}
            for i, r in enumerate(va_rows):
                row = {'image_id': r['image_id'], 'set': s, 'model': model_tag, 'true_lat': va_ll[i, 0],
                       'true_lon': va_ll[i, 1], 'pred_lat': ll['main'][i, 0], 'pred_lon': ll['main'][i, 1],
                       'err_m': e['main'][i]}
                if self_err is not None:
                    for k in ('mean', 'argmax'):
                        row.update({f'{k}_lat': ll[k][i, 0], f'{k}_lon': ll[k][i, 1], f'err_{k}_m': e[k][i]})
                    row['self_err_m'] = self_err[i]
                rows.append(row)
        res['shift_avg_mean_m'] = float(np.mean([res[s]['mean_m'] for s in tl.SHIFTS]))
        return res

    def write_rows(path, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    # ------------------------------------------------------------ one training group
    def run_group(g, arch, head, aug_kind):
        torch.manual_seed(42); np.random.seed(42); random.seed(42)
        is_post = head.startswith('post')
        net = tl.Net(arch, len(nodes) if is_post else 2).to(dev)
        groups, wd = tl.param_groups(net)
        n_per_group = [sum(p.numel() for p in gr['params']) for gr in groups]
        print(f'[{g}] {arch} {head} {aug_kind}: params per LR group {n_per_group} '
              f'of {sum(p.numel() for p in net.parameters())}, wd {wd}', flush=True)
        opt = torch.optim.AdamW(groups, weight_decay=wd)
        ema = copy.deepcopy(net).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        loss_fn = tl.make_loss(head, targets['post' if is_post else head], C, Dn, s_iso)
        src, aug = (X224, tl.LightAug()) if aug_kind == 'light' else (X256, tl.StrongAug())
        loader = DataLoader(tl.AugDataset(src, aug), batch_size=BATCH, shuffle=True, num_workers=A.workers,
                            pin_memory=True, persistent_workers=A.workers > 0, worker_init_fn=tl.worker_init,
                            generator=torch.Generator().manual_seed(42))
        hist, t_train, t0g = [], 0.0, time.time()
        for ep in range(1, A.epochs + 1):
            net.train()
            if arch == 'resnet18':      # teammate recipe: keep pretrained BN statistics fixed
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
            dt = time.time() - t0
            t_train += dt
            h = {'epoch': ep, 'loss': tot / n, 'train_seconds': dt, 'lr_head': opt.param_groups[2]['lr'],
                 'val_raw': quick(net, head), 'val_ema': quick(ema, head)}
            hist.append(h)
            print(f"[{g}] ep {ep}/{A.epochs} loss {h['loss']:.4f} val raw {h['val_raw']['main']:.1f} "
                  f"ema {h['val_ema']['main']:.1f} m ({dt:.1f}s, total {(time.time() - t_start) / 60:.1f} min)", flush=True)
            if ep in LR_DROP_EPOCHS:
                for gr in opt.param_groups:
                    gr['lr'] *= LR_DROP
        del loader
        rows, errs, P_keep = [], {}, {}
        fin_ema = evaluate(lambda s: decode(head, tl.forward_all(ema, V[s], dev)), 'ema', rows, errs, P_keep)
        fin_raw = evaluate(lambda s: decode(head, tl.forward_all(net, V[s], dev)), 'raw', rows, {})
        best = {t: min(hist, key=lambda h: h[f'val_{t}']['main']) for t in ('raw', 'ema')}
        res = {'group': g, 'arch': arch, 'head': head, 'aug': aug_kind, 'epochs': A.epochs,
               'params_per_lr_group': n_per_group, 'weight_decay': wd, 'train_seconds': t_train,
               'wall_seconds': time.time() - t0g, 'history': hist, 'final_ema': fin_ema, 'final_raw': fin_raw,
               'best_epoch_by_val': {t: {'epoch': best[t]['epoch'], 'mean_m': best[t][f'val_{t}']['main']}
                                     for t in best}}
        (A.out / f'results_{g}.json').write_text(json.dumps(res, indent=1))
        write_rows(A.out / f'pred_{g}.csv', rows)
        if is_post:
            np.savez_compressed(A.out / f'post_{g}.npz', **{k: v.astype(np.float16) for k, v in P_keep.items()})
        print(f"[done {g}] EMA-final clean {fin_ema['clean']['mean_m']:.2f} m | shift avg "
              f"{fin_ema['shift_avg_mean_m']:.2f} m | raw-final clean {fin_raw['clean']['mean_m']:.2f} m | "
              f"best-val epoch raw {best['raw']['epoch']} ({best['raw']['val_raw']['main']:.2f} m) | "
              f"train {t_train:.0f}s", flush=True)
        return res, errs, ema, P_keep

    # ------------------------------------------------------------ f+R (post hoc, no training)
    def run_fR(ema_f, P_f):
        _, F_fit = tl.forward_all(ema_f, X224, dev, features=True)
        F_fit = torch.nn.functional.normalize(F_fit, dim=1)

        def dec_fn(s):
            _, Fq = tl.forward_all(ema_f, V[s], dev, features=True)
            top, idx = (torch.nn.functional.normalize(Fq, dim=1) @ F_fit.T).topk(KNN_K, dim=1)
            wk = torch.softmax(top.double() / KNN_TAU, 1).numpy()
            sup = np.concatenate([np.broadcast_to(nodes, (len(wk),) + nodes.shape), tr_xy[idx.numpy()]], 1)
            W = np.concatenate([(1 - KNN_MIX) * P_f[s], KNN_MIX * wk], 1)
            return {'main': geo.geomedian(W, sup), 'mean': geo.post_mean(W, sup),
                    'argmax': geo.post_argmax(W, sup), 'P': W, 'support': sup}

        t0, rows, errs = time.time(), [], {}
        fin = evaluate(dec_fn, 'ema', rows, errs)
        res = {'group': 'fR', 'arch': 'convnext_tiny', 'head': 'f head + kNN (k=10, tau=0.1, 1:1)', 'aug': 'strong',
               'knn': {'k': KNN_K, 'tau': KNN_TAU, 'mix': KNN_MIX}, 'wall_seconds': time.time() - t0, 'final_ema': fin}
        (A.out / 'results_fR.json').write_text(json.dumps(res, indent=1))
        write_rows(A.out / 'pred_fR.csv', rows)
        print(f"[done fR] clean {fin['clean']['mean_m']:.2f} m | shift avg {fin['shift_avg_mean_m']:.2f} m", flush=True)
        return errs

    # ------------------------------------------------------------ schedule
    want = A.groups.split(',')
    E, dur, R, sel = {}, {}, {}, None
    for g in want:
        arch, head, aug_kind = GROUPS[g]
        if head == 'post_best':
            if sel is None:
                sel = min((k for k in ('c', 'd') if k in R), key=lambda k: R[k]['final_ema']['clean']['mean_m'])
                print(f'[select] head for e/f = {sel} ({GROUPS[sel][1]})', flush=True)
            head = GROUPS[sel][1]
        if g == 'g' and not A.smoke:
            est = dur.get('f', dur.get('e', 0.0))
            if (time.time() - t_start + est) / 60 > A.budget_min:
                print(f'[skip g] budget: elapsed {(time.time() - t_start) / 60:.1f} min + est {est / 60:.1f} min', flush=True)
                continue
        t0 = time.time()
        R[g], E[g], ema, P_keep = run_group(g, arch, head, aug_kind)
        dur[g] = time.time() - t0
        if g == 'f':
            if A.smoke or (time.time() - t_start) / 60 <= A.budget_min:
                E['fR'] = run_fR(ema, P_keep)
            else:
                print('[skip fR] budget', flush=True)
        del ema
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ paired block bootstrap (EMA final, main decoder)
    for g in E:
        E[g]['shift_avg'] = np.mean([E[g][s] for s in tl.SHIFTS], 0)
    blocks = geo.block_ids(va_xy, 20.0)
    comps = []
    if sel:
        comps += [(sel, 'a', 'clean'), (sel, 'b', 'clean'), ('e', sel, 'clean')]
    comps += [('f', 'e', 'clean'), ('f', 'e', 'shift_avg'),
              ('f', 'g', 'clean'), ('f', 'g', 'shift_avg'), ('fR', 'f', 'clean'), ('fR', 'f', 'shift_avg')]
    boot = {'selected_posterior_group': sel, 'block_m': 20.0, 'comparisons': {}}
    for x, y, s in comps:
        if x in E and y in E:
            boot['comparisons'][f'{x} - {y} [{s}]'] = geo.paired_block_bootstrap(E[x][s] - E[y][s], blocks, A.n_boot)
    (A.out / 'bootstrap.json').write_text(json.dumps(boot, indent=1))
    env.update({'durations_s': dur, 'total_minutes': (time.time() - t_start) / 60, 'selected_posterior_group': sel})
    (A.out / 'run_env.json').write_text(json.dumps(env, indent=1))
    summarize.summarize(A.out)
    print((A.out / 'summary.md').read_text(), flush=True)
    tar = Path(f'/content/walkgeo_results_{tag}.tar.gz')
    with tarfile.open(tar, 'w:gz') as tf:
        for p in sorted(A.out.iterdir()):
            tf.add(p, arcname=p.name)
    print(f'ALLDONE {tar} {(time.time() - t_start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()

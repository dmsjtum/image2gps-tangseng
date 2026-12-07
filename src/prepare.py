"""One-off preparation on the VM: uint8 image caches, walkway node sets, five fixed shifted val sets.

Outputs (in --prep): {train,val,buffer}{224,256}.npy
nodes.npy (= nodes_train.npy: OSM + grid around train photos), nodes_train_grid.npy (grid only, for d_grid),
nodes_all.npy (OSM + grid around all 1,989 photos, for the full-data retrain), node_report*.json,
shift_<name>.npy (uint8 [351,3,224,224]) preview_shifts.jpg preview_strong_aug.jpg
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_one(job):
    path, sizes = job
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')   # same as preprocess.py
        return [np.asarray(transforms.Resize((s, s), interpolation=InterpolationMode.BILINEAR, antialias=True)(im),
                           dtype=np.uint8).transpose(2, 0, 1).copy() for s in sizes]


def cache(rows, root, sizes, workers):
    with Pool(workers) as pool:
        res = pool.map(load_one, [(root / r['image_path'], sizes) for r in rows], chunksize=8)
    return [np.stack([r[k] for r in res]) for k in range(len(sizes))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path('/content/repo'))
    p.add_argument('--prep', type=Path, default=Path('/content/prep'))
    a = p.parse_args()
    sys.path.append(str(a.repo / 'project_a'))
    from common import read_rows, labels
    import torch, geo, train_lib as tl
    ds = a.repo / 'dataset'
    a.prep.mkdir(parents=True, exist_ok=True)
    tr, va, bu = read_rows(ds / 'train.csv'), read_rows(ds / 'val.csv'), read_rows(ds / 'buffer.csv')
    print(f'train {len(tr)}  val {len(va)}  buffer {len(bu)}', flush=True)
    w = os.cpu_count() or 2
    t224, t256 = cache(tr, ds, (224, 256), w)
    v224, v256 = cache(va, ds, (224, 256), w)
    b224, b256 = cache(bu, ds, (224, 256), w)
    for name, arr in (('train224', t224), ('train256', t256), ('val224', v224), ('val256', v256),
                      ('buffer224', b224), ('buffer256', b256)):
        np.save(a.prep / f'{name}.npy', arr)
    print('cache', t224.shape, t256.shape, v224.shape, v256.shape, b224.shape, b256.shape, flush=True)

    # nodes (5 m grid, 12 m radius, 3 m de-dup, fixed in the task book):
    #   train = OSM + grid around train.csv photos (screening); train_grid = grid only (d_grid);
    #   all = OSM + grid around all 1,989 photos (full-data retrain)
    S = np.load(HERE / 'osm_walk_S.npy')
    fit_xy, va_xy, bu_xy = geo.to_xy(labels(tr)), geo.to_xy(labels(va)), geo.to_xy(labels(bu))
    all_xy = np.concatenate([fit_xy, va_xy, bu_xy])
    for tag, (fxy, grid_only) in {'train': (fit_xy, False), 'train_grid': (fit_xy, True), 'all': (all_xy, False)}.items():
        nodes, n_osm, n_grid = geo.build_nodes(S, fxy, grid_only=grid_only)
        d = geo.nearest_dist(va_xy, nodes)
        rep = {'n_nodes': int(len(nodes)), 'n_osm_kept': n_osm, 'n_grid_kept': n_grid, 'grid_m': 5.0, 'radius_m': 12.0,
               'dedup_m': 3.0, 'grid_only': grid_only, 'n_fit_photos': int(len(fxy)),
               'val_to_nearest_node_m': {f'p{q}': float(np.percentile(d, q)) for q in (50, 75, 90, 95, 99, 100)},
               'val_share_gt_5m': float((d > 5).mean()), 'val_share_gt_10m': float((d > 10).mean()),
               'fit_to_nearest_node_max_m': float(geo.nearest_dist(fxy, nodes).max())}
        np.save(a.prep / f'nodes_{tag}.npy', nodes)
        (a.prep / f'node_report_{tag}.json').write_text(json.dumps(rep, indent=2))
        print('nodes', tag, json.dumps(rep), flush=True)
        if tag == 'train':
            np.save(a.prep / 'nodes.npy', nodes)
            (a.prep / 'node_report.json').write_text(json.dumps(rep, indent=2))

    # fixed synthetic shifts of the val set (evaluation only)
    V = torch.from_numpy(v224)
    shifted = {}
    for name in tl.SHIFTS:
        shifted[name] = tl.make_shift(name, V)
        np.save(a.prep / f'shift_{name}.npy', shifted[name].numpy())
        print('shift', name, 'mean pixel %.1f -> %.1f' % (V.float().mean(), shifted[name].float().mean()), flush=True)

    # previews for the reviewer: 3 val images x (clean + 5 shifts); 3 train images x 5 strong-aug draws
    def grid(rows_of_imgs):
        return Image.fromarray(np.concatenate([np.concatenate([im.permute(1, 2, 0).numpy() for im in r], 1)
                                               for r in rows_of_imgs], 0))
    pick = [0, len(va) // 2, len(va) - 1]
    grid([[V[i]] + [shifted[n][i] for n in tl.SHIFTS] for i in pick]).save(a.prep / 'preview_shifts.jpg', quality=90)
    torch.manual_seed(0)
    aug, T = tl.StrongAug(), torch.from_numpy(t256)
    mean, std = torch.tensor(tl.IMAGE_MEAN).view(3, 1, 1), torch.tensor(tl.IMAGE_STD).view(3, 1, 1)
    den = lambda z: ((z * std + mean).clamp(0, 1) * 255).round().to(torch.uint8)
    grid([[torch.from_numpy(t224[i])] + [den(aug(T[i])) for _ in range(5)] for i in (0, len(tr) // 2, len(tr) - 1)]
         ).save(a.prep / 'preview_strong_aug.jpg', quality=90)
    print('PREP_DONE', flush=True)


if __name__ == '__main__':
    main()

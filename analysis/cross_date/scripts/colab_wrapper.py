import sys, json, time, csv, shutil, argparse, tarfile
from pathlib import Path
sys.path.insert(0, '/content/repo/project_a')
import numpy as np, torch, torchvision
from torch.utils.data import DataLoader
import train_cnn
from cnn_model import Model
from common import distances, read_rows
from training_dataset import GPSDataset

OUT = Path('/content/xdate_out'); OUT.mkdir(exist_ok=True)
W = Path('/content/xdate_runs')
env = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'train_wall_seconds': {}}

def stats(d):
    return dict(n=int(len(d)), mean_m=float(d.mean()), median_m=float(np.median(d)), p90_m=float(np.quantile(d, .9)),
                within_10m=float(np.mean(d < 10)), within_25m=float(np.mean(d < 25)))

for E in ['A', 'B']:
    ds_dir = Path(f'/content/repo/dataset/xdate_{E}')
    args = argparse.Namespace(imagenet_weights=Path.home() / '.cache/torch/hub/checkpoints/resnet18-f37072fd.pth',
                              device='cuda', dataset=ds_dir)
    t = time.time()
    train_cnn.run(args, 'full', ds_dir / 'train.csv', 5, W / E, validation=False)
    env['train_wall_seconds'][E] = time.time() - t
    m = Model(); m.load_state_dict(torch.load(W / E / 'model.pt', map_location='cpu', weights_only=True), strict=True)
    m = m.to('cuda').eval()
    ds = GPSDataset(ds_dir / 'val.csv', training=False)
    preds = []
    with torch.inference_mode():
        for x, _ in DataLoader(ds, batch_size=64, num_workers=0):
            preds.append(m(x.to('cuda')).cpu().numpy())
    preds = np.concatenate(preds)
    rows = read_rows(ds_dir / 'val.csv')
    true = np.array([[float(r['latitude']), float(r['longitude'])] for r in rows])
    d = distances(preds, true)
    with open(OUT / f'predictions_{E}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['image_id', 'arm', 'true_lat', 'true_lon', 'pred_lat', 'pred_lon', 'error_m'])
        for r, tr, p, e in zip(rows, true, preds, d):
            w.writerow([r['image_id'], r.get('arm', ''), tr[0], tr[1], p[0], p[1], e])
    met = {'overall': stats(d)}
    if E == 'B':
        arms = np.array([r['arm'] for r in rows])
        for a in sorted(set(arms)): met[a] = stats(d[arms == a])
    (OUT / f'metrics_{E}.json').write_text(json.dumps(met, indent=2))
    shutil.copy(W / E / 'history.json', OUT / f'history_{E}.json')
    shutil.copy(W / E / 'training_config.json', OUT / f'training_config_{E}.json')
    print(E, json.dumps(met), flush=True)
(OUT / 'env.json').write_text(json.dumps(env, indent=2))
with tarfile.open('/content/xdate_results.tar.gz', 'w:gz') as tf:
    for p in sorted(OUT.iterdir()): tf.add(p, arcname=p.name)
print('ALLDONE', json.dumps(env), flush=True)

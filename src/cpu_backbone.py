"""CPU estimate (TASK_backbone_1205.md, CPU 折算), on the VM with no training job: per-image time of the submission
model (one member, random weights, mean decoder) for ConvNeXt-T and each arm; 8 threads, predict() on batches of 32
random 224x224 inputs (1 warm-up). estimate = 39.0 s + 274.2 s x (arm time / ConvNeXt-T time); pass if <= 420 s."""
import argparse, json, sys, tempfile, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo
from make_submission import model_module

ARMS = {'convnext_tiny': 'f', 'efficientnet_v2_s': 'effv2s', 'dinov2_vits14': 'dinov2s'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batches', type=int, default=10)
    ap.add_argument('--out', type=Path, required=True)
    A = ap.parse_args()
    torch.set_num_threads(8)
    torch.manual_seed(0)
    X = torch.randn(A.batches + 1, 32, 3, 224, 224)
    sec = {}
    for arch in ARMS:
        with tempfile.TemporaryDirectory() as d:
            m = model_module(arch, 1, 1172, Path(d) / 'model.py').get_model().eval()
        m.nodes_xy.normal_(0, 60)
        m.decoder_mean.fill_(1.0)
        m.frame.copy_(torch.tensor([geo.LAT0, geo.LON0, geo.MY, geo.MX], dtype=torch.float64))
        m.predict(X[0])                                        # warm-up, not timed
        t0 = time.perf_counter()
        for x in X[1:]:
            m.predict(x)
        sec[arch] = (time.perf_counter() - t0) / (32 * A.batches)
    r = {a: sec[a] / sec['convnext_tiny'] for a in ARMS}
    est = {a: 39.0 + 274.2 * r[a] for a in ARMS}
    lines = [f'CPU estimate: torch {torch.__version__}, {torch.get_num_threads()} threads, batch 32, '
             f'{32 * A.batches} timed images per arm, random weights']
    lines += [f'{ARMS[a]} ({a}): {1e3 * sec[a]:.1f} ms/image, ratio {r[a]:.3f}, estimate 39.0 + 274.2 x {r[a]:.3f} = '
              f'{est[a]:.1f} s -> {"PASS" if est[a] <= 420 else "FAIL"} (<= 420 s)' for a in ARMS]
    A.out.parent.mkdir(parents=True, exist_ok=True)
    A.out.write_text('\n'.join(lines) + '\n')
    A.out.with_suffix('.json').write_text(json.dumps({'torch': torch.__version__, 'threads': torch.get_num_threads(),
                                                      'sec_per_image': sec, 'ratio': r, 'estimate_s': est}, indent=1))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()

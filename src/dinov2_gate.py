"""dinov2s equivalence gate (TASK_backbone_1205.md), on the VM before any dinov2s training: 8 val images (val224 rows
0-7, normalised), fp32, eval, CPU. Features concat(cls, mean patch token) after the final norm of the official hub
dinov2_vits14 vs (1) our ViTS14 with the mapped weights and (2) the backbone of the submission model.py
(make_submission.model_module). Pass: both max |diff| <= 1e-4. Writes --out; exit 1 if not (BLOCKED, no training)."""
import argparse, os, sys, tempfile
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TOL = 1e-4


def feature_diffs(hub, X):
    import train_lib as tl
    from make_submission import model_module
    sd = tl.dinov2_hub_state(hub.eval())
    ours = tl.ViTS14().eval()
    ours.load_state_dict(sd)
    with tempfile.TemporaryDirectory() as d:
        sub = model_module('dinov2_vits14', 1, 1172, Path(d) / 'model.py').get_model().eval().members[0].backbone
    sub.load_state_dict(sd)
    with torch.no_grad():
        o = hub.forward_features(X)
        ref = torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], 1)
        return (ours(X) - ref).abs().max().item(), (sub(X) - ref).abs().max().item(), ref.abs().max().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path('/content/repo'))
    ap.add_argument('--prep', type=Path, default=Path('/content/prep'))
    ap.add_argument('--out', type=Path, required=True)
    A = ap.parse_args()
    sys.path.append(str(A.repo / 'project_a'))   # train_lib reads the ImageNet constants from the teammate code
    os.environ['XFORMERS_DISABLED'] = '1'          # the official model's own PyTorch attention path on CPU
    import train_lib as tl
    X = tl.normalize_u8(torch.from_numpy(np.load(A.prep / 'val224.npy', mmap_mode='r')[:8].copy()))
    d_ours, d_sub, scale = feature_diffs(tl.load_dinov2_hub(), X)
    ok = d_ours <= TOL and d_sub <= TOL
    txt = (f'dinov2s equivalence gate: 8 val images (val224 rows 0-7), fp32, eval, CPU, torch {torch.__version__}\nmax '
           f'|ours - hub| = {d_ours:.3e}\nmax |submission model.py backbone - hub| = {d_sub:.3e}\nmax |hub feature| = '
           f'{scale:.3f}\nthreshold {TOL:g}: {"PASS" if ok else "FAIL"}\n')
    A.out.parent.mkdir(parents=True, exist_ok=True)
    A.out.write_text(txt)
    print(txt, flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

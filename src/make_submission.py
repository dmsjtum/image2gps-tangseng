"""Build submission_walkgeo/ (model.py, preprocess.py, model.pt) from the full-data EMA weights.

model.py = submission_model.py with ARCHS / N_NODES filled in; preprocess.py = the teammate's submission
preprocess.py copied unchanged; model.pt = Model().state_dict() with the members' EMA weights, the node
coordinates (local metres), T, the decoder flag and the frame constants. Loaded back with strict=True.
ARCHS (one backbone per member) comes from each member's group (run_round2.GROUPS).
--from-package g:s=<model.pt>:i takes member g:s from members.i.* of an existing package instead of --weights.
"""
import argparse, importlib.util, json, re, shutil, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo
from run_round2 import GROUPS


def model_module(arch, n_members, n_nodes, path):
    """Write model.py (submission_model.py with ARCHS, N_NODES filled in) to path and import it. arch: one backbone
    (str) for all n_members members, or a list with one backbone per member."""
    archs = [arch] * n_members if isinstance(arch, str) else list(arch)
    src = (HERE / 'submission_model.py').read_text()
    src = re.sub(r'^ARCHS = \[.*\]$', f'ARCHS = {archs!r}', src, count=1, flags=re.M)
    path.write_text(re.sub(r'^N_NODES = \d+$', f'N_NODES = {n_nodes}', src, count=1, flags=re.M))
    spec = importlib.util.spec_from_file_location('sub_model', path)
    mdl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mdl)
    return mdl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--members', required=True, help='e.g. e:42,e:1 or f:42,dinov2s:42 (group:seed, in ensemble order)')
    ap.add_argument('--from-package', action='append', default=[], help='e.g. f:42=<model.pt>:0 (repeatable)')
    ap.add_argument('--weights', type=Path, default=Path('/content/r2_weights'))
    ap.add_argument('--fit', default='all')
    ap.add_argument('--nodes', type=Path, default=Path('/content/prep/nodes_all.npy'))
    ap.add_argument('--T', type=float, required=True)
    ap.add_argument('--decoder', choices=['gm', 'mean'], required=True)
    ap.add_argument('--preprocess', type=Path, default=Path('/content/repo/project_a/submission/preprocess.py'))
    ap.add_argument('--out', type=Path, required=True)
    A = ap.parse_args()
    members = [(m.split(':')[0], int(m.split(':')[1])) for m in A.members.split(',')]
    pkg = dict(p.split('=', 1) for p in A.from_package)   # 'g:s' -> '<model.pt>:i'
    nodes = np.load(A.nodes)
    archs = [GROUPS[g][0] for g, _ in members]
    A.out.mkdir(parents=True, exist_ok=True)
    mdl = model_module(archs, len(members), len(nodes), A.out / 'model.py')
    shutil.copy(A.preprocess, A.out / 'preprocess.py')

    model = mdl.get_model()
    state, sources = {}, []
    for i, (g, s) in enumerate(members):
        if f'{g}:{s}' in pkg:   # members.<j>.* of an existing package's model.pt, prefix dropped
            path, j = pkg[f'{g}:{s}'].rsplit(':', 1)
            pre = f'members.{int(j)}.'
            sd = {k[len(pre):]: v for k, v in torch.load(path, map_location='cpu').items() if k.startswith(pre)}
            sources.append(f'{path}:{int(j)}')
        else:
            sources.append(str(A.weights / f'{g}_s{s}_{A.fit}.pt'))
            sd = torch.load(sources[-1], map_location='cpu')
        state.update({f'members.{i}.{k}': v for k, v in sd.items()})
    state['nodes_xy'] = torch.tensor(nodes, dtype=torch.float64)
    state['temperature'] = torch.tensor(A.T, dtype=torch.float64)
    state['decoder_mean'] = torch.tensor(1.0 if A.decoder == 'mean' else 0.0, dtype=torch.float64)
    state['frame'] = torch.tensor([geo.LAT0, geo.LON0, geo.MY, geo.MX], dtype=torch.float64)
    model.load_state_dict(state, strict=True)
    torch.save(model.state_dict(), A.out / 'model.pt')
    model2 = mdl.get_model()
    model2.load_state_dict(torch.load(A.out / 'model.pt', map_location='cpu'), strict=True)
    info = {'members': members, 'fit': A.fit, 'n_nodes': int(len(nodes)), 'T': A.T, 'decoder': A.decoder,
            'model_pt_bytes': (A.out / 'model.pt').stat().st_size, 'torch': torch.__version__,
            'preprocess_from': str(A.preprocess), 'archs': archs, 'weights_from': sources}
    print('SUBMISSION', json.dumps(info), flush=True)
    (A.out.parent / 'submission_info.json').write_text(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()

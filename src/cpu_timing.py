"""CPU timing with torch.set_num_threads(2) (README section 10.4), run on the VM with no training job.

--mode estimate: before the final weights exist. Uses submission_model.py with one member (random weights) and
  the teammate's preprocess.py. Times: reading + preprocessing of all images in --csv; loading one member's
  state dict; one member's forward on --subset images (extrapolated to all images); the geometric-median decode
  of all images (random-weight posteriors, a pessimistic case). Writes the JSON read by analyze_round2.py.
--mode package: times the finished submission directory end to end on all images: preprocess, model
  construction + load_state_dict(model.pt), predict in batches of --batch.
"""
import argparse, importlib.util, io, json, sys, time
from pathlib import Path
import torch


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['estimate', 'package'], required=True)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--submission', type=Path, help='package mode: dir with model.py, preprocess.py, model.pt')
    ap.add_argument('--model-py', type=Path, help='estimate mode: submission_model.py')
    ap.add_argument('--preprocess-py', type=Path, help='estimate mode: teammate preprocess.py')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--subset', type=int, default=320)
    ap.add_argument('--out', type=Path, required=True)
    A = ap.parse_args()
    torch.set_num_threads(A.threads)
    res = {'mode': A.mode, 'threads': A.threads, 'batch': A.batch, 'torch': torch.__version__}
    sub = A.submission
    t0 = time.perf_counter()
    pre = load_module(sub / 'preprocess.py' if sub else A.preprocess_py, 'sub_preprocess')
    mdl = load_module(sub / 'model.py' if sub else A.model_py, 'sub_model')
    X, _ = pre.prepare_data(str(A.csv))
    res['n_images'] = len(X)
    res['prep_s'] = time.perf_counter() - t0
    if A.mode == 'package':
        t0 = time.perf_counter()
        model = mdl.get_model()
        model.load_state_dict(torch.load(sub / 'model.pt', map_location='cpu'))
        model.eval()
        res['load_s'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        out = []
        for i in range(0, len(X), A.batch):
            out += model.predict(X[i:i + A.batch])
        res['predict_s'] = time.perf_counter() - t0
        res['total_s'] = res['prep_s'] + res['load_s'] + res['predict_s']
        res['n_members'] = len(model.members)
        res['torch_threads_seen'] = torch.get_num_threads()
        res['model_pt_bytes'] = (sub / 'model.pt').stat().st_size
        res['n_out'] = len(out)
    else:
        model = mdl.get_model().eval()
        buf = io.BytesIO()
        torch.save(model.members[0].state_dict(), buf)
        t0 = time.perf_counter()
        buf.seek(0)
        model.members[0].load_state_dict(torch.load(buf, map_location='cpu'))
        res['member_load_s'] = time.perf_counter() - t0
        n = min(A.subset, len(X))
        with torch.inference_mode():
            model.members[0](torch.stack(X[:A.batch]))          # warm-up, not timed
            t0 = time.perf_counter()
            logits = [model.members[0](torch.stack(X[i:min(i + A.batch, n)])) for i in range(0, n, A.batch)]
            t_sub = time.perf_counter() - t0
            res['member_forward_subset_s'] = t_sub
            res['member_forward_s'] = t_sub * len(X) / n
            Z = torch.cat(logits).double()
            P = torch.softmax(Z[torch.arange(len(X)) % n], 1)    # posteriors for all images, rows reused
            C = torch.randn(P.shape[1], 2, dtype=torch.float64) * 60
            t0 = time.perf_counter()
            mdl.geomedian(P, C)
            res['decode_s'] = time.perf_counter() - t0
        res['torch_threads_seen'] = torch.get_num_threads()
    A.out.write_text(json.dumps(res, indent=1))
    print('CPU_TIMING', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()

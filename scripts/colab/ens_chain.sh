#!/bin/bash
# Ensemble package chain (TASK_ensemble_1206.md), after bb_chain.sh / bb_stage3.sh / t4_chain4.sh. Uploaded as
# /content/bb_chain.sh (as bb_stage3.sh was), so bb_keepalive.py works unchanged; vm_bg.sh starts it detached from the
# kernel through /content/job.sh ("GO_END=<epoch> bash /content/bb_chain.sh"). One process at a time; the Mac fetches
# each stage's outputs as soon as its marker is in /content/chain.log.
# Uploaded before the start: /content/ens_bundle.tar.gz (code/: geo, train_lib, prepare, run_round2, make_submission,
# submission_model, osm_walk_S.npy); /content/old_pkg.tar.part_* (tar of submission_walkgeo/{model.py, preprocess.py,
# model.pt}, unchanged, in 8 MiB parts). Resume on a fresh VM only: /content/dinov2s_s42_all.pt.part_* and
# /content/wparts_in_sha256.txt (the weights fetched from the first VM): no retrain.
#   SETUP_DONE    sparse clone (read-only) of the teammate repo pinned to dfb8feb, code, prepare.py (caches, nodes_all);
#                 no torchvision weights are fetched
#   PKG_OK        existing package unpacked; sha256 of its three files = README 12.1
#   NODES_OK      prep nodes_all.npy == nodes_xy of the existing model.pt, max |diff| 0 (else FAIL_NODES: stop, nothing
#                 trained or packaged)
#   RETRAIN_DONE  dinov2s seed 42 on all 1,989 photos: run_round2 --fit all (nodes_all, 16 epochs),
#                 --save-weights dinov2s
#   WEIGHTS_DONE  its EMA weights in 8 MiB parts + sha256 (resume: WEIGHTS_IN_OK instead of both)
#   WAIT_PACK_GO  until /content/pack_go.txt (written after the lead's REVIEW_PASSED); none by GO_END (epoch; default
#                 chain start + 36 min) -> PACK_GO_TIMEOUT, CHAIN_DONE
#   PACKS_DONE    posterior mean, preprocess.py of the existing package: t1 = f:42 (members.0.* of the existing
#                 model.pt), T 1 (regression); f07 = f:42, T 0.7; d07 = dinov2s:42, T 0.7; ensemble = f:42 + dinov2s:42,
#                 T 0.7
#   TESTS_DONE    T1-T3 on val rows 0-31 -> final/tests.txt (a failure: FAIL_TESTS, stop)
#   PACKAGE_DONE  ensemble: __pycache__ dropped, model.pt in 8 MiB parts, sha256 of the three files and every part
#   TEST_SUBMISSION_DONE  T4: test_submission.py --all-images on the ensemble under taskset -c 0,1 -> CHAIN_DONE
cd /content
log() { echo "$(date -u +%H:%M:%S) $*" >> /content/chain.log; }
SHA=dfb8feb04b58d035044c6377f0b90ad0e5115c9b; OLD=/content/old_pkg; F=/content/final; E=$F/ensemble
WD=/content/r2_weights; W8=$WD/dinov2s_s42_all.pt; GO_END=${GO_END:-$(( $(date +%s) + 36 * 60 ))}
log "START GO_END=$(date -u -d @$GO_END +%H:%M:%S)"
( set -eo pipefail
  if [ ! -d /content/repo/.git ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --no-checkout \
      https://github.com/xkaiyue/CIS5190_Tangseng_project.git /content/repo
    cd /content/repo
    git cat-file -e "$SHA^{commit}" 2>/dev/null || git fetch --depth 1 origin $SHA
    git sparse-checkout set --no-cone '/dataset/' '!/dataset/**/*.zip' '/project_a/*.py' '/project_a/submission/*.py'
    git checkout $SHA
  fi
  cd /content/repo && git log -1 --format='repo HEAD %H %cd'
  ls dataset/images/*.jpg | wc -l; wc -l dataset/train.csv dataset/val.csv dataset/buffer.csv
  sha256sum dataset/train.csv dataset/val.csv dataset/buffer.csv
  mkdir -p /content/walkgeo && tar xzf /content/ens_bundle.tar.gz -C /content/walkgeo && ls -l /content/walkgeo
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "nproc $(nproc)"; free -g
  lscpu | grep -E "Model name|^CPU\(s\)|Thread"
  python -c "import torch, torchvision, numpy, PIL; print('torch', torch.__version__, 'tv', torchvision.__version__, 'np', numpy.__version__, 'PIL', PIL.__version__)"
  cd /content/walkgeo && python prepare.py --repo /content/repo --prep /content/prep
) > /content/setup.out 2>&1 || { log FAIL_SETUP; exit 1; }
NP=$(nproc); W=$(( NP > 6 ? 6 : NP ))
log "SETUP_DONE nproc=$NP workers=$W $(nvidia-smi --query-gpu=name --format=csv,noheader) mem=$(free -g | awk '/Mem/{print $2}')G"
mkdir -p $OLD $F && cat /content/old_pkg.tar.part_* | tar xf - -C $OLD && cd $OLD \
  && sha256sum -c - > $F/old_pkg_check.txt 2>&1 <<'EOF' && log PKG_OK || { log FAIL_PKG; exit 1; }
b0fea323e7f6c28dc48e7047c26c52bab5d0dae9d2c9678ee409df110d39fda3  model.pt
8b5b9a2ce7e2bb446031dbe97a96770dded6a9596f105d4b457c34549fef77b8  model.py
0fc62f4e0366f6abda3ce31d4a7362264623822c9d79c55a01c9316a8fa98a54  preprocess.py
EOF
cd /content/walkgeo
python -B - > $F/nodes_check.txt 2>&1 <<'PY' && log NODES_OK || { log FAIL_NODES; exit 1; }
import numpy as np, torch
a = np.load('/content/prep/nodes_all.npy')
b = torch.load('/content/old_pkg/model.pt', map_location='cpu', weights_only=True)['nodes_xy'].numpy()
d = float(np.abs(a - b).max()) if a.shape == b.shape else float('inf')
print(f'prep nodes_all.npy {a.shape} {a.dtype} vs submission_walkgeo nodes_xy {b.shape} {b.dtype}: max |diff| = {d!r}')
raise SystemExit(0 if d == 0 else 1)
PY
if [ -s /content/wparts_in_sha256.txt ]; then   # resume on a fresh VM: the weights fetched from the first VM
  mkdir -p $WD && cat /content/dinov2s_s42_all.pt.part_* > $W8 && cd $WD \
    && grep ' dinov2s_s42_all.pt$' /content/wparts_in_sha256.txt | sha256sum -c - > $F/weights_in.txt 2>&1 \
    && log WEIGHTS_IN_OK || { log FAIL_WEIGHTS_IN; exit 1; }
else
  python run_round2.py --fit all --out /content/r2all --groups dinov2s --seeds 42 --save-weights dinov2s --workers $W \
    > /content/r2all.log 2>&1 || { log FAIL_RETRAIN; exit 1; }
  log "RETRAIN_DONE $(grep -o 'ep [0-9]*/[0-9]* loss [0-9.]*' /content/r2all.log | tail -1)"
  mkdir -p /content/wparts && cd /content/wparts && split -b 8m $W8 dinov2s_s42_all.pt.part_ \
    && (cd $WD && sha256sum dinov2s_s42_all.pt) > sha256.txt && sha256sum dinov2s_s42_all.pt.part_* >> sha256.txt \
    || { log FAIL_WEIGHTS_SPLIT; exit 1; }
  log "WEIGHTS_DONE parts=$(ls dinov2s_s42_all.pt.part_* | wc -l) bytes=$(stat -c %s $W8)"
fi
log WAIT_PACK_GO
while [ ! -s /content/pack_go.txt ] && [ $(date +%s) -lt $GO_END ]; do sleep 10; done
[ -s /content/pack_go.txt ] || { log PACK_GO_TIMEOUT; log CHAIN_DONE; exit 0; }
log "PACK_GO $(head -1 /content/pack_go.txt)"
cd /content/walkgeo
mk() {   # mk <name> <members> <T> [--from-package ...] -> $F/<name>/submission_<name>
  local n=$1 m=$2 t=$3; shift 3
  mkdir -p $F/$n && python -B make_submission.py --members $m "$@" --T $t --decoder mean \
    --preprocess $OLD/preprocess.py --out $F/$n/submission_$n > $F/$n/make_submission.out 2>&1
}
FP="--from-package f:42=$OLD/model.pt:0"
mk t1 f:42 1 $FP && mk f07 f:42 0.7 $FP && mk d07 dinov2s:42 0.7 && mk ensemble f:42,dinov2s:42 0.7 $FP \
  && log PACKS_DONE || { log FAIL_PACKAGE; exit 1; }
python -B - > $F/tests.txt 2>&1 <<'PY' && log TESTS_DONE || { log FAIL_TESTS; exit 1; }
import filecmp, importlib.util, numpy as np, torch
from pathlib import Path
F = Path('/content/final')
D = {'old': Path('/content/old_pkg'), **{n: F / n / f'submission_{n}' for n in ('t1', 'f07', 'd07', 'ensemble')}}
SD = {n: torch.load(d / 'model.pt', map_location='cpu', weights_only=True) for n, d in D.items()}


def predict(n, X):   # the package's own model.py with a strict load of its model.pt
    spec = importlib.util.spec_from_file_location(f'pkg_{n}', D[n] / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.get_model()
    m.load_state_dict(SD[n], strict=True)
    return np.array(m.eval().predict(X))


n_eq = lambda a, b, keys: sum(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k]) for k in keys)
mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
X = (torch.from_numpy(np.load('/content/prep/val224.npy', mmap_mode='r')[:32].copy()).float() / 255 - mean) / std
Y = {n: predict(n, X) for n in D}
so, s1, se = SD['old'], SD['t1'], SD['ensemble']
k1 = list(so) == list(s1)
e1, d1 = n_eq(so, s1, so) if k1 else 0, np.abs(Y['t1'] - Y['old']).max()
t1 = k1 and e1 == len(so) and d1 == 0
print(f'T1 t1 (f:42 = members.0.* of submission_walkgeo/model.pt, T 1, mean) vs submission_walkgeo: same keys in the '
      f'same order {k1}; {e1}/{len(so)} tensors torch.equal (same dtype); max |lat/lon diff| on val rows 0-31 '
      f'{d1:.3e} deg -> {"PASS" if t1 else "FAIL"}')
m0, m0e = [k for k in so if k.startswith('members.0.')], [k for k in se if k.startswith('members.0.')]
e2 = n_eq(so, se, m0) if m0 == m0e else 0
t2 = m0 == m0e and e2 == len(m0)
print(f'T2 ensemble members.0.* vs submission_walkgeo members.0.*: same keys {m0 == m0e}; {e2}/{len(m0)} tensors '
      f'torch.equal (same dtype) -> {"PASS" if t2 else "FAIL"}')
d3 = np.abs(Y['ensemble'] - (Y['f07'] + Y['d07']) / 2).max()
print(f'T3 ensemble (T 0.7) vs midpoint of f07 and d07 (T 0.7 each) on val rows 0-31: max |lat/lon diff| {d3:.3e} deg '
      f'(<= 1e-9) -> {"PASS" if d3 <= 1e-9 else "FAIL"}')
pp = filecmp.cmp(D['old'] / 'preprocess.py', D['ensemble'] / 'preprocess.py', shallow=False)
print(f'ensemble: T {se["temperature"].item()}, decoder_mean {se["decoder_mean"].item()}, nodes_xy equal to '
      f'submission_walkgeo {torch.equal(se["nodes_xy"], so["nodes_xy"])}; preprocess.py byte-identical {pp}')
raise SystemExit(0 if t1 and t2 and d3 <= 1e-9 and pp else 1)
PY
SUB=$E/submission_ensemble; P=$E/parts
rm -rf $SUB/__pycache__
mkdir -p $P && cd $P && split -b 8m $SUB/model.pt model.pt.part_ || { log FAIL_SPLIT; exit 1; }
ls model.pt.part_* > $E/parts.txt
[ -s $E/parts.txt ] || { log FAIL_PARTS_EMPTY; exit 1; }
cd $E && sha256sum submission_ensemble/model.py submission_ensemble/preprocess.py submission_ensemble/model.pt > sha256.txt \
  && (cd $P && sha256sum $(cat $E/parts.txt)) >> sha256.txt || { log FAIL_SHA256; exit 1; }
log "PACKAGE_DONE parts=$(wc -l < $E/parts.txt) bytes=$(stat -c %s $SUB/model.pt)"
lscpu -e > $F/lscpu_e.txt 2>&1
mkdir -p /content/tscheck/cache && cp /content/repo/project_a/test_submission.py /content/repo/project_a/common.py /content/tscheck/
cd /content/tscheck && t0=$(date +%s.%N)
taskset -c 0,1 python -B test_submission.py --submission $SUB --dataset /content/repo/dataset --all-images \
  > $F/test_submission_vm.txt 2>&1
rc=$?; t1=$(date +%s.%N)
echo "test_submission exit $rc; wall $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.1f", b - a}') s; taskset -c 0,1" >> $F/test_submission_vm.txt
python - >> $F/tests.txt 2>&1 <<'PY'
import json
t = open('/content/final/test_submission_vm.txt').read()
try:
    r = json.loads(t[t.index('{'):t.rindex('}') + 1])
    e = r['total_seconds'] * 120 / 1989
    print(f"T4 test_submission.py --all-images, ensemble, taskset -c 0,1: passed {r['passed']} (n {r['n']}); init+preprocess "
          f"{r['init_and_preprocess_seconds']:.1f} s, inference {r['inference_seconds']:.1f} s, total {r['total_seconds']:.1f} s;"
          f" x 120/1,989 = {e:.1f} s (<= 120 s) -> {'PASS' if r['passed'] and e <= 120 else 'FAIL'}")
except ValueError:
    print('T4 test_submission.py: no JSON report -> FAIL (see test_submission_vm.txt)')
PY
python -c "import torch, torchvision, numpy; print('VM torch', torch.__version__, 'torchvision', torchvision.__version__, 'numpy', numpy.__version__)" > $F/versions.txt
log TEST_SUBMISSION_DONE
log CHAIN_DONE

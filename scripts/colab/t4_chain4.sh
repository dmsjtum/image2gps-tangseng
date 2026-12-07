#!/bin/bash
# Fourth phase-3 VM chain. One process at a time and no waiting for the local side; the local watchdog fetches each
# stage's outputs as soon as its marker appears in /content/chain.log.
#   a. full-data retrain of the selected configuration (f, seed 42); package (T = 1.0, posterior-mean decoder); in the
#      same step: drop __pycache__ from the package (make_submission imports model.py, which writes it; it broke the
#      earlier `sha256sum submission_walkgeo/*` and with it the split), split model.pt into 8 MiB parts, write
#      parts.txt (must be non-empty), sha256 of the three files and of every part; only then PACKAGE_DONE.
#   b. teammate contract check (test_submission.py), then the course evaluator on val.csv (CPU timing not repeated).
#   c. f seeds 1 and 2;  d. learning curve, 25/50/75 % of the shooting points x seeds 42 and 1.
# START_AT resumes on a fresh VM (setup always runs): a = everything; b = checks on a package uploaded to
# /content/final/submission_walkgeo, then c and d; c = c and d only. /content/skip_* files skip runs already fetched.
cd /content
log() { echo "$(date -u +%H:%M:%S) $*" >> /content/chain.log; }
SA=${START_AT:-a}
log "START $SA"
bash /content/walkgeo_setup2.sh > /content/setup.out 2>&1 || { log FAIL_SETUP; exit 1; }
NP=$(nproc); W=$(( NP > 6 ? 6 : NP ))
log "SETUP_DONE nproc=$NP workers=$W $(nvidia-smi --query-gpu=name --format=csv,noheader) mem=$(free -g | awk '/Mem/{print $2}')G"
F=/content/final; SUB=$F/submission_walkgeo; P=$F/parts; mkdir -p $F
cd /content/walkgeo
if [ "$SA" = a ]; then
  python run_round2.py --fit all --out /content/r2all --groups f --seeds 42 --workers $W > /content/r2all.log 2>&1 || { log FAIL_RETRAIN; exit 1; }
  log RETRAIN_DONE
  python make_submission.py --members f:42 --T 1.0 --decoder mean --out $SUB > $F/make_submission.out 2>&1 || { log FAIL_PACKAGE; exit 1; }
  rm -rf $SUB/__pycache__
  rm -rf $P && mkdir -p $P && cd $P && split -b 8m $SUB/model.pt model.pt.part_ || { log FAIL_SPLIT; exit 1; }
  ls model.pt.part_* > $F/parts.txt
  [ -s $F/parts.txt ] || { log FAIL_PARTS_EMPTY; exit 1; }
  cd $F && sha256sum submission_walkgeo/model.py submission_walkgeo/preprocess.py submission_walkgeo/model.pt > sha256.txt \
    && (cd $P && sha256sum $(cat $F/parts.txt)) >> sha256.txt || { log FAIL_SHA256; exit 1; }
  log "PACKAGE_DONE parts=$(wc -l < $F/parts.txt) bytes=$(stat -c %s $SUB/model.pt)"
fi
if [ "$SA" = a ] || [ "$SA" = b ]; then
  mkdir -p /content/tscheck/cache && cp /content/repo/project_a/test_submission.py /content/repo/project_a/common.py /content/tscheck/
  cd /content/tscheck && python test_submission.py --submission $SUB --dataset /content/repo/dataset --all-images \
    > $F/test_submission_vm.txt 2>&1; echo "test_submission exit $?" >> $F/test_submission_vm.txt
  log TEST_SUBMISSION_DONE
  cd /content/repo/project_a && python eval_project_a.py --model $SUB/model.py --preprocess $SUB/preprocess.py \
    --weights $SUB/model.pt --csv /content/repo/dataset/val.csv > $F/eval_val.txt 2>&1
  python -c "import torch, torchvision; print('VM torch', torch.__version__, 'torchvision', torchvision.__version__)" > $F/versions.txt
  log EVAL_DONE
fi
cd /content/walkgeo
for s in 1 2; do
  [ -f /content/skip_f$s ] && continue
  python run_round2.py --out /content/r2 --groups f --seeds $s --workers $W > /content/r2_f$s.log 2>&1 && log "F${s}_DONE" || log "FAIL_F$s"
done
for s in 42 1; do for fr in 0.25 0.5 0.75; do   # seed-major: one full seed across fractions first (budget)
  [ -f /content/skip_lc_${fr}_$s ] && continue
  python run_round2.py --out /content/lc --groups f --seeds $s --frac $fr --workers $W > /content/lc_s${s}_$fr.log 2>&1 \
    && log "LC_DONE frac=$fr seed=$s" || log "FAIL_LC frac=$fr seed=$s"
done; done
log CHAIN_DONE

#!/bin/bash
# Third phase-3 VM chain (after the T4 session was lost at ~11:17 UTC). One training process at a time; the local
# side fetches each stage's outputs as soon as its marker appears in /content/chain.log.
#   a. full-data retrain of the selected configuration (f, seed 42), package with T = 1.0 and the posterior-mean
#      decoder; then wait for /content/go_checks (uploaded once the package is fetched and its sha256 checked)
#   b. teammate contract check (test_submission.py), then the course evaluator on val.csv; no training running
#      (CPU timing not repeated: 324.4 s from the lost T4 session)
#   c. f seeds 1 and 2;  d. learning curve, 25/50/75 % of the shooting points x seeds 42 and 1.
# g seeds 1 and 2 are not run: g is in no pre-registered criterion.
# START_AT resumes on a fresh VM after a loss (setup always runs): a = everything; b = checks on a package uploaded to
# /content/final/submission_walkgeo, then c and d; c = f seeds and learning curve only. /content/skip_* files skip
# runs already fetched.
cd /content
log() { echo "$(date -u +%H:%M:%S) $*" >> /content/chain.log; }
log "START ${START_AT:-a}"
bash /content/walkgeo_setup2.sh > /content/setup.out 2>&1 || { log FAIL_SETUP; exit 1; }
NP=$(nproc); W=$(( NP > 6 ? 6 : NP ))
log "SETUP_DONE nproc=$NP workers=$W $(nvidia-smi --query-gpu=name --format=csv,noheader) mem=$(free -g | awk '/Mem/{print $2}')G"
F=/content/final; SUB=$F/submission_walkgeo; mkdir -p $F
cd /content/walkgeo
if [ "${START_AT:-a}" = a ]; then
  python run_round2.py --fit all --out /content/r2all --groups f --seeds 42 --workers $W > /content/r2all.log 2>&1 || { log FAIL_RETRAIN; exit 1; }
  log RETRAIN_DONE
  python make_submission.py --members f:42 --T 1.0 --decoder mean --out $SUB > $F/make_submission.out 2>&1 || { log FAIL_PACKAGE; exit 1; }
  cd $F && sha256sum submission_walkgeo/* > sha256.txt && split -b 40m submission_walkgeo/model.pt model.pt.part_ && ls model.pt.part_* > parts.txt
  log PACKAGE_DONE
  while [ ! -f /content/go_checks ]; do sleep 5; done
  log CHECKS_START
fi
if [ "${START_AT:-a}" = a ] || [ "${START_AT}" = b ]; then
  [ "${START_AT}" = b ] && log CHECKS_START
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
if true; then
  for s in 1 2; do
    [ -f /content/skip_f$s ] && continue
    python run_round2.py --out /content/r2 --groups f --seeds $s --workers $W > /content/r2_f$s.log 2>&1 && log "F${s}_DONE" || log "FAIL_F$s"
  done
fi
for fr in 0.25 0.5 0.75; do for s in 42 1; do
  [ -f /content/skip_lc_${fr}_$s ] && continue
  python run_round2.py --out /content/lc --groups f --seeds $s --frac $fr --workers $W > /content/lc_s${s}_$fr.log 2>&1 \
    && log "LC_DONE frac=$fr seed=$s" || log "FAIL_LC frac=$fr seed=$s"
done; done
log CHAIN_DONE

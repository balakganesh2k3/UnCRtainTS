#!/bin/bash
# Ablation launcher for the full-covariance UnCRtainTS project.
#
# Put this file and summarize_ablations.py in  UnCRtainTS/model/  and run from there.
#
# Usage (examples):
#   bash run_ablations.sh                       # all groups
#   bash run_ablations.sh base stab             # only the baselines and the stability ablations
#   MAXPAR=3 GPUS="0 1" N=800 bash run_ablations.sh
#   DRYRUN=1 bash run_ablations.sh              # print the commands, run nothing
#
# Groups (each ablation changes ONE thing compared with ${TAG}_full):
#   base   ${TAG}_diag, ${TAG}_full                                 baselines (run these first)
#   stab   noclip, noinit, nobn, noguard                            remove one stability measure
#   loss   covlr, beta, meanonly                                    loss / training variants
#   seeds  diag_s2, diag_s3, full_s2, full_s3                       extra seeds for the main comparison
#
# Settings (environment variables):
#   N       training samples per run (default 800; 400 is faster). Same N for ALL runs, or they are not comparable.
#   E       epochs (default 5; keep 5, because --unfreeze_after 2 unfreezes the backbone after 2 epochs)
#   MAXPAR  how many runs at the same time (default 2). Check GPU memory with nvidia-smi first.
#   GPUS    GPU ids, used round-robin, e.g. "0 1" (default "0")
#   NW      data loader workers per run (default 8)
#   TAG     prefix for experiment names (default v2). A NEW tag keeps old results from being skipped.
#
# IMPORTANT: run this only with the FIXED data loader (no target date among the inputs).
set -u
U=${USER:-$(whoami)}
export CODE=${CODE:-/local/$U/code/UnCRtainTS}
cd "$CODE/model" || exit 1
source /local/$U/venv/bin/activate

R=${R:-/local/$U/data/SEN12MSCRTS}
C=${C:-/local/$U/ckpt/model.pth.tar}      # the authors' pretrained diagonal checkpoint
E=${E:-5}; N=${N:-800}; TAG=${TAG:-v2}; MAXPAR=${MAXPAR:-2}; NW=${NW:-8}
read -ra GPUARR <<< "${GPUS:-0}"
mkdir -p "$CODE/logs"

COMMON="--loss MGNLL --use_sar --region asiaWest --eval_region asiaWest --root1 $R --root2 $R --scale_by 10.0 --epochs $E --max_samples_count $N --batch_size 1 --num_workers $NW --lr 1e-4 --rdm_seed 1"
WARM="--trained_checkp $C --unfreeze_after 2 --bn_eval"
GUARD="--skip_nonfinite --max_nonfinite 300"
FULL="--covmode full --grad_clip 1.0"

GROUPS_TO_RUN=("$@"); [ ${#GROUPS_TO_RUN[@]} -eq 0 ] && GROUPS_TO_RUN=(base stab loss seeds)

JOBS=()
# ONLY="v2_diag v2_full v2_noclip" -> run just these jobs (names as printed by DRYRUN=1)
add() { if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $1 "* ]]; then return; fi; JOBS+=("$1::$2"); }
for g in "${GROUPS_TO_RUN[@]}"; do
  case $g in
    base)
      add ${TAG}_diag      "--covmode diag --grad_clip 1.0 $WARM $GUARD"
      add ${TAG}_full      "$FULL $WARM $GUARD" ;;
    stab)
      add ${TAG}_noclip    "--covmode full --grad_clip 0 $WARM $GUARD"
      add ${TAG}_noinit    "$FULL $WARM $GUARD --cov_init_scale 1.0"
      add ${TAG}_nobn      "$FULL --trained_checkp $C --unfreeze_after 2 $GUARD"
      add ${TAG}_noguard   "$FULL $WARM" ;;
    loss)
      add ${TAG}_covlr     "$FULL $WARM $GUARD --cov_lr_mult 0.1"
      add ${TAG}_beta      "$FULL $WARM $GUARD --beta_nll 0.5"
      add ${TAG}_meanonly  "$FULL $WARM $GUARD --mean_only_epochs 2" ;;
    seeds)
      add ${TAG}_diag_s2   "--covmode diag --grad_clip 1.0 $WARM $GUARD --rdm_seed 2"
      add ${TAG}_diag_s3   "--covmode diag --grad_clip 1.0 $WARM $GUARD --rdm_seed 3"
      add ${TAG}_full_s2   "$FULL $WARM $GUARD --rdm_seed 2"
      add ${TAG}_full_s3   "$FULL $WARM $GUARD --rdm_seed 3" ;;
    *) echo "unknown group: $g (use base stab loss seeds)"; exit 1 ;;
  esac
done

run_one() {   # run_one NAME GPU FLAGS...
  local name=$1 gpu=$2; shift 2
  if [ -f results/$name/test_metrics.json ]; then
    echo "skip train $name (done)"
  else
    echo "=== start $name on gpu $gpu  $(date)"
    CUDA_VISIBLE_DEVICES=$gpu python train_reconstruct.py --experiment_name $name $COMMON "$@" > "$CODE/logs/$name.txt" 2>&1
    local rc=$?
    echo "=== end   $name rc=$rc  $(date)"
  fi
  # export predictions (every 10th of 300 test samples) for eval_cov.py; skipped if training failed or diverged
  if [ -f results/$name/test_metrics.json ] && [ ! -d inference_$TAG/$name ]; then
    CUDA_VISIBLE_DEVICES=$gpu python test_reconstruct.py --experiment_name $name --weight_folder ./results --res_dir ./inference_$TAG \
      --export_every 10 --max_samples_count 300 --root1 $R --root2 $R --region asiaWest --eval_region asiaWest --input_t 3 --use_sar \
      > "$CODE/logs/export_$name.txt" 2>&1
    echo "=== exported $name rc=$?"
  fi
}

echo "TAG=$TAG  N=$N  E=$E  MAXPAR=$MAXPAR  GPUS=${GPUARR[*]}  jobs=${#JOBS[@]}"
i=0
for spec in "${JOBS[@]}"; do
  name=${spec%%::*}; flags=${spec#*::}
  gpu=${GPUARR[$((i % ${#GPUARR[@]}))]}; i=$((i+1))
  if [ "${DRYRUN:-0}" = "1" ]; then
    echo "[dry] CUDA_VISIBLE_DEVICES=$gpu python train_reconstruct.py --experiment_name $name $COMMON $flags"
    continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAXPAR" ]; do sleep 30; done
  run_one "$name" "$gpu" $flags &
  sleep 10
done
wait
[ "${DRYRUN:-0}" = "1" ] && exit 0

echo "=== summary"
python summarize_ablations.py "$TAG" results ../logs | tee "$CODE/logs/ablation_$TAG.txt"

# likelihood / calibration comparison on the exported samples (same seed only: use the seed-1 runs)
MODELS=()
for n in diag full noclip noinit nobn noguard covlr beta meanonly; do
  d=$(ls -d inference_$TAG/${TAG}_$n/export/epoch_*/test 2>/dev/null | tail -1)
  [ -n "$d" ] && MODELS+=("$n=$d")
done
MASKARG=""; [ -d eval_masks ] && MASKARG="--masks eval_masks"
if [ ${#MODELS[@]} -ge 2 ]; then
  python eval_cov.py --models "${MODELS[@]}" $MASKARG --out eval_out_$TAG | tee "$CODE/logs/eval_cov_$TAG.txt"
fi
echo ABLATIONS_FINISHED

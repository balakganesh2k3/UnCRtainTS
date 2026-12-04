#!/bin/bash
export CODE=/local/$USER/code/UnCRtainTS
cd $CODE/model
source /local/$USER/venv/bin/activate
R=/local/$USER/data/SEN12MSCRTS
C=/local/$USER/ckpt/model.pth.tar
E=${E:-5}
COMMON="--loss MGNLL --use_sar --region asiaWest --eval_region asiaWest --root1 $R --root2 $R --scale_by 10.0 --epochs $E --batch_size 1 --num_workers 20 --rdm_seed 1"
WARM="--trained_checkp $C --unfreeze_after 2 --bn_eval"
GUARD="--skip_nonfinite --max_nonfinite 300"
mkdir -p $CODE/logs
run() {
  name=$1; shift
  if [ -f results/$name/test_metrics.json ]; then echo "skip $name (done)"; return; fi
  echo "=== start $name $(date)"
  python train_reconstruct.py --experiment_name $name "$@" > $CODE/logs/$name.txt 2>&1
  echo "=== end   $name $(date)"
}
for name in "$@"; do
  case $name in
    fd_full_warm) run fd_full_warm --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 ;;
    fd_diag_ctrl) run fd_diag_ctrl --covmode diag $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 ;;
    *) echo "unknown run name: $name" ;;
  esac
done
echo FD_ALL_FINISHED

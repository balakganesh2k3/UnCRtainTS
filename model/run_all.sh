#!/bin/bash
export CODE=/local/$USER/code/UnCRtainTS
cd $CODE/model
source /local/$USER/venv/bin/activate
R=/local/$USER/data/SEN12MSCRTS
C=/local/$USER/ckpt/model.pth.tar
E=${E:-5}; N=${N:-400}
COMMON="--loss MGNLL --use_sar --region asiaWest --eval_region asiaWest --root1 $R --root2 $R --scale_by 10.0 --epochs $E --max_samples_count $N --batch_size 1 --num_workers 20 --rdm_seed 1"
WARM="--trained_checkp $C --unfreeze_after 2 --bn_eval"
GUARD="--skip_nonfinite"
mkdir -p $CODE/logs
run() {
  name=$1; shift
  if [ -f results/$name/test_metrics.json ]; then echo "skip $name"; return; fi
  echo "=== start $name $(date)"
  python train_reconstruct.py --experiment_name $name "$@" > $CODE/logs/$name.txt 2>&1
  echo "=== end   $name $(date)"
}
for name in "$@"; do
  case $name in
    diag_ctrl)    run diag_ctrl    --covmode diag $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 ;;
    full_warm)    run full_warm    --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 ;;
    abl_noclip)   run abl_noclip   --covmode full $COMMON $WARM --lr 1e-4 --grad_clip 0 ;;
    abl_lr1e-2)   run abl_lr1e-2   --covmode full $COMMON $WARM --lr 1e-2 --grad_clip 1.0 --epochs 2 ;;
    full_scratch) run full_scratch --covmode full $COMMON $GUARD --lr 1e-4 --grad_clip 1.0 --cov_init_sigma 0.3 --mean_only_epochs 2 ;;
    abl_covlr)    run abl_covlr    --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 --cov_lr_mult 0.1 ;;
    abl_beta)     run abl_beta     --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 --beta_nll 0.5 ;;
    abl_meanonly) run abl_meanonly --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 --mean_only_epochs 2 ;;
    abl_init)     run abl_init     --covmode full $COMMON $WARM $GUARD --lr 1e-4 --grad_clip 1.0 --cov_init_scale 1.0 ;;
  esac
done
echo ALL_FINISHED

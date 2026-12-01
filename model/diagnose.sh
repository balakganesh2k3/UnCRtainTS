#!/usr/bin/env bash
export CODE=/local/$USER/code/UnCRtainTS
cd $CODE/model || exit 1
source /local/$USER/venv/bin/activate
R=/local/$USER/data/SEN12MSCRTS
C=/local/$USER/ckpt/model.pth.tar
mkdir -p $CODE/logs
G="--loss MGNLL --use_sar --region asiaWest --eval_region asiaWest --root1 $R --root2 $R --trained_checkp $C --unfreeze_after 1 --scale_by 10.0 --max_samples_count 64 --epochs 2 --batch_size 1 --lr 1e-4 --grad_clip 1.0 --num_workers 20"

if [ -f inference_pre/diagonal_1/test_metrics.json ]; then
  echo "skip pretrained (done)"
else
  echo "pretrained model on 64 test samples: $(date)"
  python test_reconstruct.py --experiment_name diagonal_1 --weight_folder $CODE/results --res_dir $CODE/model/inference_pre \
    --root2 $R --region asiaWest --max_samples_count 64 --batch_size 1 --export_every -1 > $CODE/logs/pre64.txt 2>&1
fi

gate () {
  name=$1; shift
  if [ -f results/$name/test_metrics.json ]; then echo "skip $name (done)"; return; fi
  echo "run $name: $(date)"
  python train_reconstruct.py --experiment_name $name "$@" $G > $CODE/logs/$name.txt 2>&1
}
gate gateA_diag    --covmode diag
gate gateB_full_bn --covmode full --bn_eval
gate gateC_diag_bn --covmode diag --bn_eval
echo DIAG_DONE
python show_table.py

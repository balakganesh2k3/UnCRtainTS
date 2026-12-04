#!/bin/bash
export CODE=/local/$USER/code/UnCRtainTS
cd $CODE/model
source /local/$USER/venv/bin/activate
R=/local/$USER/data/SEN12MSCRTS
E=${E:-5}; NAME=${NAME:-fd_full_scratch}
echo "=== start $NAME $(date)"
python train_reconstruct.py --experiment_name $NAME --covmode full --loss MGNLL --use_sar --region asiaWest --eval_region asiaWest --root1 $R --root2 $R --scale_by 10.0 --epochs $E --batch_size 1 --num_workers 20 --rdm_seed 1 --lr 1e-4 --grad_clip 1.0 --skip_nonfinite --max_nonfinite 300 --cov_init_sigma 0.3 --mean_only_epochs 2 > $CODE/logs/$NAME.txt 2>&1
echo "=== end   $NAME $(date)"

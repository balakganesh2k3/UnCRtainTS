"""Save per-pixel cloud masks (and coverage) for the exported test samples.
Run from UnCRtainTS/model/ on DSLab, AFTER the export (same --export_every and --max_samples_count).
Output: <out>/mask-<idx>.npy  (H,W) float in [0,1] = share of the 3 input frames in which the pixel is cloudy
        <out>/coverage.json   {idx: mean cloud coverage of the 3 inputs}
"""
import argparse, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))          # repo root, so that `data.dataLoader` imports
from data.dataLoader import SEN12MSCRTS

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--region', default='asiaWest')
p.add_argument('--n', type=int, default=300, help='same value as --max_samples_count of the export')
p.add_argument('--every', type=int, default=10, help='same value as --export_every of the export')
p.add_argument('--out', default='eval_masks')
a = p.parse_args()

ds = SEN12MSCRTS(a.root, split='test', region=a.region, sample_type='cloudy_cloudfree', n_input_samples=3, sampler='fixed')
os.makedirs(a.out, exist_ok=True)
cov = {}
for idx in range(0, min(a.n, len(ds)), a.every):
    s = ds[idx]
    m = np.asarray(s['input']['masks'], dtype=np.float64)
    m = m.reshape(m.shape[0], *m.shape[-2:]).mean(0)
    np.save(os.path.join(a.out, f'mask-{idx}.npy'), m.astype(np.float32))
    c = np.asarray(s['input']['coverage'], dtype=np.float64)
    cov[idx] = float(c.mean())
    print(idx, 'coverage %.2f' % cov[idx], 'pixel cloudy-in-all %.2f' % (m >= 0.999).mean(), flush=True)
json.dump(cov, open(os.path.join(a.out, 'coverage.json'), 'w'), indent=1)
print('wrote', len(cov), 'masks to', a.out)
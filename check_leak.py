import sys, argparse
from data.dataLoader import SEN12MSCRTS
p = argparse.ArgumentParser(); p.add_argument('--root', required=True)
p.add_argument('--region', default='asiaWest'); p.add_argument('--step', type=int, default=5)
a = p.parse_args()
bad = 0
for split in ['train', 'val', 'test']:
    ds = SEN12MSCRTS(a.root, split=split, region=a.region,
                     sample_type='cloudy_cloudfree', n_input_samples=3, sampler='fixed')
    n = 0
    for i in range(0, len(ds), a.step):
        s = ds[i]; n += 1
        if s['target']['idx'] in list(s['input']['idx']):
            bad += 1; print('LEAK', split, i)
    print(f'{split}: checked {n} samples')
print('all splits leak-free' if bad == 0 else f'{bad} LEAKS FOUND')
sys.exit(bad > 0)

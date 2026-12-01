import json, os
rows = [('pretrained (64)', 'inference_pre/diagonal_1'),
        ('A diag, old', 'results/gateA_diag'),
        ('C diag+bn, old', 'results/gateC_diag_bn'),
        ('D diag+bn, FIXED', 'results/gateD_diag_bn'),
        ('F full+bn, FIXED', 'results/gateF_full_bn')]
for name, d in rows:
    p = os.path.join(d, 'test_metrics.json')
    if not os.path.exists(p):
        print(f'{name:20s} MISSING'); continue
    m = json.load(open(p))
    print(f'{name:20s}', {k: round(m[k], 4) for k in ['RMSE', 'SSIM', 'SAM', 'PSNR'] if k in m})

"""Collect test metrics of all runs whose name starts with <tag>_ into one table.

Usage (from UnCRtainTS/model/):
    python summarize_ablations.py v2 results ../logs

Prints a table and writes ablation_<tag>.csv next to the logs folder argument.
The seed runs (..._s2, ..._s3) are also summarised as mean +- std together with the seed-1 run.
"""
import csv, glob, json, os, statistics, sys

tag = sys.argv[1]
resdir = sys.argv[2] if len(sys.argv) > 2 else 'results'
logdir = sys.argv[3] if len(sys.argv) > 3 else '../logs'
COLS = ['RMSE', 'PSNR', 'SSIM', 'SAM', 'UCE SE', 'AUCE SE']

rows = []
for d in sorted(glob.glob(os.path.join(resdir, f'{tag}_*'))):
    name = os.path.basename(d)
    short = name[len(tag) + 1:]
    log = os.path.join(logdir, name + '.txt')
    txt = open(log, errors='ignore').read() if os.path.exists(log) else ''
    tm = os.path.join(d, 'test_metrics.json')
    m = json.load(open(tm)) if os.path.exists(tm) else {}
    if m:
        status = 'ok'
    elif 'DIVERGED' in txt:
        status = 'DIVERGED'
    else:
        status = 'failed or running'
    rows.append(dict(run=short, status=status, **{c: m.get(c) for c in COLS}))


def fmt(v, c):
    if v is None:
        return '-'
    return f'{v:.4f}' if c in ('RMSE', 'UCE SE', 'AUCE SE') else f'{v:.3f}'


head = ['run', 'status'] + COLS
print('\t'.join(head))
for r in rows:
    print('\t'.join([r['run'], r['status']] + [fmt(r[c], c) for c in COLS]))

# mean +- std over seeds for diag and full (seed 1 has no suffix)
for base in ('diag', 'full'):
    grp = [r for r in rows if r['status'] == 'ok' and (r['run'] == base or r['run'].startswith(base + '_s'))]
    if len(grp) >= 2:
        parts = []
        for c in COLS:
            vals = [r[c] for r in grp if r[c] is not None]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            parts.append(f'{c} {statistics.mean(vals):.4f} +- {sd:.4f}')
        print(f'\n{base}: {len(grp)} seeds -> ' + ', '.join(parts))

out = os.path.join(logdir, f'ablation_{tag}.csv') if os.path.isdir(logdir) else f'ablation_{tag}.csv'
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(head)
    for r in rows:
        w.writerow([r['run'], r['status']] + [r[c] for c in COLS])
print(f'\nwritten: {out}')

"""Evaluate exported predictions of one or more models (full and diagonal) on the same test samples.

Reads  <export_dir>/img-<idx>_pred.npy, _target.npy and _covar.npy (13x13xHxW) or _var.npy (13xHxW).
Reports per model and per cloud bin:
  - NLL per pixel (13 bands, reflectance units after undoing scale_by), computed from the exported covariance
  - squared Mahalanobis distance: mean should be about 13, median about 12.34 if the covariance is calibrated
  - NDVI coverage: share of pixels where the true NDVI lies inside the predicted 68% / 95% interval
    (delta method; with and without the band covariance term of the same model)
  - mean predicted correlation matrix and empirical correlation matrix of the standardised errors
Usage:
  python eval_cov.py --models full=<export dir> diag=<export dir> --masks eval_masks --out eval_out
"""
import argparse, glob, json, math, os, re
import numpy as np

K = 13
BINS = ['all', 'clear', 'partial', 'cloudy']


def chol(S):
    try:
        return np.linalg.cholesky(S), np.ones(len(S), bool)
    except np.linalg.LinAlgError:
        L = np.zeros_like(S); ok = np.ones(len(S), bool)
        for i in range(len(S)):
            try: L[i] = np.linalg.cholesky(S[i])
            except np.linalg.LinAlgError: ok[i] = False
        return L, ok


def load_sample(d, i):
    pred = np.load(os.path.join(d, f'img-{i}_pred.npy')).astype(np.float64)
    targ = np.load(os.path.join(d, f'img-{i}_target.npy')).astype(np.float64)
    H, W = pred.shape[-2:]
    pred, targ = pred.reshape(K, H, W), targ.reshape(K, H, W)
    cf = os.path.join(d, f'img-{i}_covar.npy')
    if os.path.exists(cf):
        cov = np.load(cf).astype(np.float64).reshape(K, K, H, W)
    else:
        var = np.load(os.path.join(d, f'img-{i}_var.npy')).astype(np.float64).reshape(K, H, W)
        cov = np.zeros((K, K, H, W))
        for k in range(K): cov[k, k] = var[k]
    return pred, targ, cov


class Acc:
    def __init__(self):
        self.n = 0; self.nll = 0.0; self.d2 = []
        self.zz = np.zeros((K, K)); self.pc = np.zeros((K, K)); self.nbad = 0
        self.nd = 0; self.h = np.zeros(4)  # 68 cov, 95 cov, 68 ind, 95 ind

    def add(self, e, S, pred, targ, red, nir):
        L, ok = chol(S)
        if not ok.all():
            self.nbad += int((~ok).sum()); e, S, L = e[ok], S[ok], L[ok]; pred, targ = pred[:, ok], targ[:, ok]
        if len(e) == 0: return
        w = np.linalg.solve(L, e[..., None])[..., 0]
        d2 = (w ** 2).sum(1)
        logdet = 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1)
        nll = 0.5 * (K * math.log(2 * math.pi) + logdet + d2)
        sd = np.sqrt(np.clip(np.diagonal(S, axis1=1, axis2=2), 1e-18, None))
        z = e / sd
        self.n += len(e); self.nll += nll.sum(); self.d2.append(d2)
        self.zz += z.T @ z
        self.pc += (S / (sd[:, :, None] * sd[:, None, :])).sum(0)
        # NDVI = (NIR - Red) / (NIR + Red), delta-method variance from the 2x2 band covariance
        pr, pn, tr, tn = pred[red], pred[nir], targ[red], targ[nir]
        v = ((pn + pr) > 0.05) & ((tn + tr) > 0.05)
        if v.any():
            pr, pn, tr, tn, Sv = pr[v], pn[v], tr[v], tn[v], S[v]
            nd_p, nd_t = (pn - pr) / (pn + pr), (tn - tr) / (tn + tr)
            gn, gr = 2 * pr / (pn + pr) ** 2, -2 * pn / (pn + pr) ** 2
            var_c = gn**2 * Sv[:, nir, nir] + gr**2 * Sv[:, red, red] + 2 * gn * gr * Sv[:, nir, red]
            var_i = gn**2 * Sv[:, nir, nir] + gr**2 * Sv[:, red, red]
            err = np.abs(nd_p - nd_t)
            for j, (vv, zc) in enumerate([(var_c, 1.0), (var_c, 1.96), (var_i, 1.0), (var_i, 1.96)]):
                self.h[j] += (err <= zc * np.sqrt(np.clip(vv, 0, None))).sum()
            self.nd += int(v.sum())

    def result(self):
        if self.n == 0: return None
        d2 = np.concatenate(self.d2)
        zz = self.zz / self.n
        sd = np.sqrt(np.diag(zz)); emp = zz / np.outer(sd, sd)   # uncentred second moment of standardised errors
        pc = self.pc / self.n
        off = ~np.eye(K, dtype=bool)
        r = dict(pixels=int(self.n), nll=self.nll / self.n, d2_mean=float(d2.mean()), d2_median=float(np.median(d2)),
                 mean_abs_offdiag_pred_corr=float(np.abs(pc[off]).mean()), mean_abs_offdiag_emp_corr=float(np.abs(emp[off]).mean()),
                 pred_corr=pc.tolist(), emp_corr=emp.tolist(), bad_covariances=self.nbad)
        if self.nd:
            r.update(ndvi_pixels=self.nd, ndvi_cov68=self.h[0] / self.nd, ndvi_cov95=self.h[1] / self.nd,
                     ndvi_cov68_no_band_cov=self.h[2] / self.nd, ndvi_cov95_no_band_cov=self.h[3] / self.nd)
        return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True, help='name=export_dir, e.g. full=inference_fd/fd_full_warm/export/epoch_1/test')
    ap.add_argument('--masks', default=None, help='folder made by make_masks.py (enables clear / partial / cloudy bins)')
    ap.add_argument('--out', default='eval_out')
    ap.add_argument('--max_pix', type=int, default=20000, help='random pixels per image and bin')
    ap.add_argument('--red', type=int, default=3, help='index of the red band (B4 in the standard order)')
    ap.add_argument('--nir', type=int, default=7, help='index of the NIR band (B8 in the standard order)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    results = {}
    for spec in a.models:
        name, d = spec.split('=', 1)
        ids = sorted(int(re.search(r'img-(\d+)_pred', f).group(1)) for f in glob.glob(os.path.join(d, 'img-*_pred.npy')))
        if not ids: raise SystemExit(f'no img-*_pred.npy in {d}')
        accs = {b: Acc() for b in BINS}
        rng = np.random.default_rng(a.seed)    # same seed per model -> same pixels for every model
        for i in ids:
            pred, targ, cov = load_sample(d, i)
            mf = os.path.join(a.masks, f'mask-{i}.npy') if a.masks else None
            m = np.load(mf).reshape(-1) if (mf and os.path.exists(mf)) else None
            e_all = (pred - targ).reshape(K, -1).T
            S_all = cov.reshape(K, K, -1).transpose(2, 0, 1)
            S_all = 0.5 * (S_all + S_all.transpose(0, 2, 1))
            P, T = pred.reshape(K, -1), targ.reshape(K, -1)
            finite = np.isfinite(e_all).all(1) & np.isfinite(S_all).reshape(len(S_all), -1).all(1)
            sel = {'all': finite}
            if m is not None:
                sel.update(clear=finite & (m < 1e-6), partial=finite & (m > 1e-6) & (m < 0.999), cloudy=finite & (m >= 0.999))
            for b, mask in sel.items():
                idx = np.flatnonzero(mask)
                if len(idx) > a.max_pix: idx = rng.choice(idx, a.max_pix, replace=False)
                if len(idx): accs[b].add(e_all[idx], S_all[idx], P[:, idx], T[:, idx], a.red, a.nir)
        results[name] = {b: accs[b].result() for b in BINS}
        results[name]['n_images'] = len(ids)
    json.dump(results, open(os.path.join(a.out, 'eval_summary.json'), 'w'), indent=1)

    print('\n=== summary (reflectance units) ===')
    for name, res in results.items():
        print(f"\n{name}  ({res['n_images']} images)")
        print(f"{'bin':8s}{'pixels':>9s}{'NLL':>9s}{'d2 mean':>9s}{'d2 med':>8s}{'|r| pred':>9s}{'|r| emp':>8s}{'NDVI68':>8s}{'NDVI95':>8s}{'68 noCov':>9s}{'95 noCov':>9s}")
        for b in BINS:
            r = res[b]
            if r is None: print(f'{b:8s}  (no pixels)'); continue
            print(f"{b:8s}{r['pixels']:9d}{r['nll']:9.2f}{r['d2_mean']:9.2f}{r['d2_median']:8.2f}{r['mean_abs_offdiag_pred_corr']:9.3f}{r['mean_abs_offdiag_emp_corr']:8.3f}"
                  f"{r.get('ndvi_cov68', float('nan')):8.3f}{r.get('ndvi_cov95', float('nan')):8.3f}{r.get('ndvi_cov68_no_band_cov', float('nan')):9.3f}{r.get('ndvi_cov95_no_band_cov', float('nan')):9.3f}")
    print('\nCalibrated: d2 mean about 13, d2 median about 12.34, NDVI68 about 0.683, NDVI95 about 0.950.')

    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        names = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B9', 'B10', 'B11', 'B12']
        for name, res in results.items():
            bins = [b for b in BINS if res[b] is not None]
            fig, ax = plt.subplots(2, len(bins), figsize=(3.4 * len(bins), 6.4), squeeze=False)
            for j, b in enumerate(bins):
                for row, key, title in [(0, 'pred_corr', 'predicted'), (1, 'emp_corr', 'empirical')]:
                    im = ax[row, j].imshow(np.array(res[b][key]), vmin=-1, vmax=1, cmap='RdBu_r')
                    ax[row, j].set_title(f'{name}: {title}, {b}', fontsize=8)
                    ax[row, j].set_xticks(range(K)); ax[row, j].set_yticks(range(K))
                    ax[row, j].set_xticklabels(names, rotation=90, fontsize=6); ax[row, j].set_yticklabels(names, fontsize=6)
            fig.colorbar(im, ax=ax, shrink=0.6); fig.savefig(os.path.join(a.out, f'corr_{name}.png'), dpi=130); plt.close(fig)
        print('heatmaps saved in', a.out)
    except Exception as ex:
        print('no heatmaps:', ex)


if __name__ == '__main__':
    main()
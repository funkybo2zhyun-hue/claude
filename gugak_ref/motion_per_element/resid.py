# residual (local) motion inside each band after removing the band's own translation; dominant period of local vertical motion
import numpy as np, sys
for tag in sys.argv[1:]:
    F = np.load(f'E:/gugak_tmp/refmot/{tag}_flow.npy').astype(np.float32)   # every 2nd frame
    n, h, w, _ = F.shape; NB = 6; bh = h // NB
    out = []
    for i in range(NB):
        b = F[:, i * bh:(i + 1) * bh]
        med = np.median(b.reshape(n, -1, 2), 1)[:, None, None, :]
        r = np.hypot(*(b - med).transpose(3, 0, 1, 2))
        # local vertical motion time series in 8 column cells -> period by autocorrelation
        cells = (b[..., 1] - med[..., 1]).reshape(n, bh, 8, w // 8)[:, :, :, :].mean((1, 3))
        per = []
        for c in range(8):
            s = cells[:, c] - cells[:, c].mean()
            if s.std() < 0.05: continue
            ac = np.correlate(s, s, 'full')[n - 1:]; ac /= ac[0]
            pk = [k for k in range(2, n - 1) if ac[k] > ac[k - 1] and ac[k] > ac[k + 1] and ac[k] > 0.2]
            if pk: per.append(pk[0] * 2 / 29.97)
        out.append(f'b{i} resid p50 {np.median(np.percentile(r.reshape(n, -1), 50, 1)):.2f} p90 {np.median(np.percentile(r.reshape(n, -1), 90, 1)):.2f} px/f@960; local-vy period s {np.round(np.median(per), 2) if per else "-"} ({len(per)}/8 cells)')
    print(tag); print('\n'.join('  ' + o for o in out))

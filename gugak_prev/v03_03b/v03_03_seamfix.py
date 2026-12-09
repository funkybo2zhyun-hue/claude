# 03-2 v03b: the 3 folding-screen panel seams removed from every plate-derived layer.
# Path: per row, the seam's dark core (wobbles +-3 px) tracked on the plate's high-pass; band |x-path|<=6 refilled:
# low frequency = row-wise linear interpolation between the clean columns either side (strokes/glints continue across),
# grain = the plate's own fine texture from 14 px beside the band (left half from the left, right half from the right).
import numpy as np, cv2
_P = cv2.imread('C:/gl/v03/up/03-2_plate.png').astype(np.float32)
_H, _W = _P.shape[:2]
_L = _P.mean(2); _hp = _L - cv2.GaussianBlur(_L, (0, 0), 4)
_hpv = cv2.blur(_hp, (1, 31))
SEAMS = []
for c in (670, 1332, 1992):
    win = np.arange(c - 10, c + 11)
    px = win[np.argmin(_hpv[:, win], 1)].astype(np.float32)
    px = cv2.GaussianBlur(cv2.medianBlur(px.reshape(-1, 1).astype(np.float32), 5), (1, 0), 0, sigmaY=20).ravel() if False else px
    from scipy.ndimage import median_filter, gaussian_filter1d
    px = gaussian_filter1d(median_filter(px, 61, mode='nearest'), 8)
    SEAMS.append(px)
HB = 6; GAP = 14
def fix(A, rows=None):
    """A: HxWx3 (or a row slice of the frame given by rows=(y0,y1)), float32. Returns a seam-free copy."""
    A = A.astype(np.float32).copy(); y0 = 0 if rows is None else rows[0]; h = A.shape[0]
    xs = np.arange(A.shape[1], dtype=np.float32)[None, :]
    HF = A - cv2.GaussianBlur(A, (0, 0), 1.2)
    for px in SEAMS:
        p = px[y0:y0 + h][:, None]
        xl = np.clip(np.floor(p - HB - 1).astype(int), 0, A.shape[1] - 1); xr = np.clip(np.ceil(p + HB + 1).astype(int), 0, A.shape[1] - 1)
        ri = np.arange(h)[:, None]
        # low freq from 3-px means beside the band
        Lv = np.mean([A[ri, np.clip(xl - k, 0, A.shape[1] - 1)] for k in range(3)], 0); Rv = np.mean([A[ri, np.clip(xr + k, 0, A.shape[1] - 1)] for k in range(3)], 0)
        Lv = cv2.GaussianBlur(Lv, (0, 0), sigmaX=0.01, sigmaY=1.0) if Lv.shape[0] > 3 else Lv
        Rv = cv2.GaussianBlur(Rv, (0, 0), sigmaX=0.01, sigmaY=1.0) if Rv.shape[0] > 3 else Rv
        c0 = int(np.floor(p.min() - HB - 3)); c1 = int(np.ceil(p.max() + HB + 4))
        X = xs[:, c0:c1]; u = np.clip((X - xl) / np.maximum(xr - xl, 1), 0, 1)[..., None]
        low = Lv * (1 - u) + Rv * u
        sl = np.clip((X - GAP - HB).astype(int), 0, A.shape[1] - 1); sr = np.clip((X + GAP + HB).astype(int), 0, A.shape[1] - 1)
        g = HF[ri, sl] * (1 - u) + HF[ri, sr] * u
        g *= 1.0 / np.sqrt((1 - u) ** 2 + u ** 2)        # keep grain strength across the crossover
        d = np.abs(X - p)[..., None]; wgt = np.clip((HB + 1.5 - d) / 2.0, 0, 1)
        A[:, c0:c1] = A[:, c0:c1] * (1 - wgt) + (low + g) * wgt
    return A

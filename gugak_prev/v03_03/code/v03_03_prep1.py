# 03-2 prep step 1: (a) panel seams out as a static multiplicative layer, (b) silk weave out by FFT notch as a static additive layer.
# Both are put back on top of every frame, so they never ride on moving parts.
import numpy as np, cv2, sys
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
D = 'C:/gl/v03/p03'
a = cv2.imread('C:/gl/v03/up/03-2_plate.png').astype(np.float32); H, W = a.shape[:2]
g = a.mean(2)
# ---- seams: per column, narrow dark line. find exact columns from the high-pass column profile
hp = g - cv2.blur(g, (21, 1)); col = hp.mean(0)
seams = []
for c0 in (669, 1331, 1992):
    win = np.arange(c0 - 6, c0 + 7); seams.append(int(win[np.argmin(col[win])]))
print('seam cols', seams, col[seams].round(1))
# clean by row-wise linear interpolation across a 9 px band (seam is ~3 px dark + faint light rim); ratio layer keeps the line exactly
clean = a.copy(); ratio = np.ones_like(a); SEAM = np.zeros_like(a)
for c in seams:
    x0, x1 = c - 4, c + 5
    L_ = a[:, x0 - 3:x0].mean(1); R_ = a[:, x1:x1 + 3].mean(1)
    for j, x in enumerate(range(x0, x1)):
        w = (j + 0.5) / (x1 - x0); clean[:, x] = L_ * (1 - w) + R_ * w
    ratio[:, x0:x1] = np.clip((a[:, x0:x1] + 1) / (clean[:, x0:x1] + 1), 0.2, 1.6)
    # seam = the line only: running vertical median of (plate - interpolation) per column, so glints crossing the band stay in the plate
    from scipy.ndimage import median_filter
    prof = median_filter(a[:, x0:x1] - clean[:, x0:x1], size=(101, 1, 1), mode='nearest')
    SEAM[:, x0:x1] = prof; clean[:, x0:x1] = a[:, x0:x1] - prof
# interpolation loses the weave inside the band; add back weave sampled 9 px left (same weave phase every ~3 px period is close enough at 9 px band)
# (the weave layer below is computed on 'clean', so the band gets weave from the notch residual anyway)
# ---- weave: FFT notch on luminance-independent per channel
def notch(ch):
    F = np.fft.fftshift(np.fft.fft2(ch)); M = np.log1p(np.abs(F))
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[:H, :W]; r = np.hypot((yy - cy) / H, (xx - cx) / W)
    M = M.astype(np.float32); m1 = cv2.blur(M, (31, 31)); med = cv2.blur(np.minimum(M, m1 + 0.5), (31, 31))   # robust local background
    pk = (M - med > TH) & (r > 0.12)          # strong periodic peaks away from the image content frequencies
    pk = cv2.dilate(pk.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    F2 = F.copy(); F2[pk] = F2[pk] * np.exp(med[pk] - M[pk])   # pull peak magnitude down to the local background
    return np.real(np.fft.ifft2(np.fft.ifftshift(F2))).astype(np.float32), pk.mean()
base = np.zeros_like(clean)
for k in range(3):
    base[..., k], frac = notch(clean[..., k])
weave = clean - base
print('notched frac', round(float(frac) * 100, 3), '% weave rms', round(float(weave.std()), 2), 'abs p99', round(float(np.percentile(np.abs(weave), 99)), 1))
np.save('E:/gugak_tmp/v03_03/base.npy', base); np.save('E:/gugak_tmp/v03_03/weave.npy', weave.astype(np.float16)); np.save('E:/gugak_tmp/v03_03/seamratio.npy', ratio.astype(np.float16)); np.save('E:/gugak_tmp/v03_03/seamadd.npy', SEAM.astype(np.float16))   # additive form reconstructs exactly
cv2.imwrite(f'{D}/base.png', np.clip(base, 0, 255).astype(np.uint8))
cv2.imwrite(f'{D}/weave_x4.png', np.clip(128 + weave[380:620, 560:880] * 4, 0, 255).astype(np.uint8))
cv2.imwrite(f'{D}/cmp_seam.png', np.hstack([a[380:620, 600:760], np.clip(base[380:620, 600:760], 0, 255), np.clip(base * ratio + weave * 0, 0, 255)[380:620, 600:760]]).astype(np.uint8))
cv2.imwrite(f'{D}/cmp_boat.png', np.vstack([a[560:720, 1800:2140], np.clip(base[560:720, 1800:2140], 0, 255)]).astype(np.uint8))
rec = base + weave + SEAM; print('reconstruction max err', float(np.abs(rec - a).max()).__round__(2))

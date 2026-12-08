# 03-2 prep step 5: boat matte v2 = difference key against the boat-free fill.
# The boat is a dark ink silhouette on a lighter ground, so alpha = how far each pixel is pulled from the clean ground (pw)
# toward the ink colour. That gives true soft edges and keeps thin lines (pole, rails, rope) at partial alpha, instead of
# a dilated blob that carries a halo of sky/water. Below the hull only the SAM core counts (the painted reflection is dark
# too and must stay on the water); the rope gets a thin-line (ridge) key in its own box.
# Writes boat_a2.npy (alpha) and boat_pm2.npy (premultiplied foreground = I - (1-a) B, from base).
import numpy as np, cv2
E = 'E:/gugak_tmp/v03_03'; D = 'C:/gl/v03/p03'
base = np.load(f'{E}/base.npy').astype(np.float32); pw = np.clip(np.load(f'{E}/plate_noboat.npy').astype(np.float32), 0, 255)
sam = np.load(f'{E}/boat_sam.npy')[2].astype(np.uint8)
H, W = sam.shape
I = base.mean(2); B = pw.mean(2)
core = cv2.erode(sam, np.ones((5, 5), np.uint8))
ink = float(np.median(I[core > 0])); print('ink L', round(ink, 1), 'ground L near boat', round(float(np.median(B[cv2.dilate(sam, np.ones((25, 25), np.uint8)) > 0])), 1))
inkmap = np.full_like(I, ink)
# key
den = np.maximum(B - inkmap, 12.0)
Ik = cv2.GaussianBlur(I, (0, 0), 0.9)                       # weave-free luminance for the key only (fg colour keeps the weave)
key = np.clip((B - Ik - 6.0) / (den - 3.0), 0, 1)
# region: SAM dilated 7 + rail/pole box above the stern + rope box
reg = cv2.dilate(sam, np.ones((15, 15), np.uint8)).astype(bool)
reg[560:640, 2060:2135] = True            # rails + pole tip above the stern
# hull bottom per column (lowest SAM core row); below it only the core counts
ys, xs = np.nonzero(core)
bottom = np.full(W, -1);
for x in np.unique(xs): bottom[x] = ys[xs == x].max()
bottom_s = bottom.copy().astype(np.float32)
yy = np.arange(H)[:, None]
below = (yy > bottom_s[None, :] + 1) & (bottom_s[None, :] >= 0)
a = np.where(reg & ~below, key, 0.0)
corek = core.astype(bool) & (cv2.dilate((key > 0.15).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0); corek[560:640, 2060:2135] = False
a = np.maximum(a, cv2.GaussianBlur(corek.astype(np.float32), (0, 0), 0.6))
# rope: thin dark ridge in its box (from the stern down-right into the water)
ry0, ry1, rx0, rx1 = 640, 700, 2070, 2160
sub = I[ry0:ry1, rx0:rx1]; ridge = cv2.GaussianBlur(sub, (0, 0), 3.0) - cv2.GaussianBlur(sub, (0, 0), 0.7)
rope = np.clip((ridge - 3.0) / 10.0, 0, 1)
# keep only the connected thin structure that touches the stern (drop weave / ripple speckle)
lab_n, lab, st, _ = cv2.connectedComponentsWithStats((rope > 0.25).astype(np.uint8), 8)
keep = np.zeros_like(rope, bool)
for k in range(1, lab_n):
    if st[k, 4] >= 25 and st[k, 2] >= 18: keep |= lab == k
rope = rope * cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
a[ry0:ry1, rx0:rx1] = np.maximum(a[ry0:ry1, rx0:rx1] * (~below[ry0:ry1, rx0:rx1]), rope)
# speckle: drop isolated small islands of alpha outside the core
isl_n, isl, st, _ = cv2.connectedComponentsWithStats((a > 0.15).astype(np.uint8), 8)
big = np.zeros(isl_n, bool); big[1:] = st[1:, 4] >= 30
a = a * (big[isl] | (a > 0.9))
a = a.astype(np.float32)
# the panel seam at x=1992 left a faint residue inside the hull in base: bridge its 9 px band from the neighbours so it does not ride with the boat
for x in range(1988, 1997):
    w = (x - 1987) / 10.0; base[540:740, x] = base[540:740, 1987] * (1 - w) + base[540:740, 1997] * w
pm = base - (1 - a[..., None]) * pw
pm = np.clip(pm, 0, None) * (a[..., None] > 0.004)
np.save(f'{E}/boat_a2.npy', a); np.save(f'{E}/boat_pm2.npy', pm.astype(np.float32))
y0, y1, x0, x1 = 560, 720, 1840, 2200
vis = cv2.cvtColor((a[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
grey = np.full_like(base, 180.0)
comp = pm + (1 - a[..., None]) * grey
cv2.imwrite(f'{D}/q_matte2.png', np.vstack([cv2.resize(m, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for m in (np.clip(base[y0:y1, x0:x1], 0, 255).astype(np.uint8), vis, np.clip(comp[y0:y1, x0:x1], 0, 255).astype(np.uint8))]))
print('alpha px >0.5', int((a > 0.5).sum()), 'old', int((np.load(f'{E}/boat_alpha.npy') > 0.5).sum()))

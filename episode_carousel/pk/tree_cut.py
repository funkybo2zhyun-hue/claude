# tree cut-out: SAM 2.1 (box + points) gives the tree region; an ink key gives exact twig edges;
# carved cream lines enclosed by the trunk/limbs are kept opaque.
# usage: python tree_cut.py in.png out.png
import sys, numpy as np, torch
from PIL import Image
from scipy import ndimage as ndi
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

src, dst = sys.argv[1], sys.argv[2]
im = np.array(Image.open(src).convert('RGB')).astype(np.float32) / 255
H, W = im.shape[:2]

# paper colour = median of the outer 3% border
b = max(4, int(0.03 * min(H, W)))
border = np.concatenate([im[:b].reshape(-1, 3), im[-b:].reshape(-1, 3), im[:, :b].reshape(-1, 3), im[:, -b:].reshape(-1, 3)])
paper = np.median(border, 0)
lum = im @ np.array([0.299, 0.587, 0.114])
plum = paper @ np.array([0.299, 0.587, 0.114])
ink = np.percentile(lum, 1.0)
# ink key: 0 at paper, 1 at ink (soft ramp gives anti-aliased twig edges)
a_key = np.clip((plum - 0.06 - lum) / (plum - 0.06 - ink - 0.12), 0, 1)

# tree bbox from the ink key
ys, xs = np.where(a_key > 0.5)
x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
print('bbox', x0, y0, x1, y1, 'img', W, H, 'paper', paper.round(3))

# SAM 2.1 large: box + positive points on trunk / limbs, negative points on paper corners
ck = 'C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt'
model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', ck, device='cpu')
pred = SAM2ImagePredictor(model)
pred.set_image((im * 255).astype(np.uint8))
dark = a_key > 0.8
# positive points: column centres of the dark mask at several heights inside the trunk/limbs
pos = []
for fy in (0.95, 0.85, 0.75, 0.6, 0.45, 0.3):
    y = int(y0 + fy * (y1 - y0)); row = np.where(dark[y])[0]
    if len(row):
        # widest dark run on that row
        runs = np.split(row, np.where(np.diff(row) > 1)[0] + 1); r = max(runs, key=len); pos.append([int(r.mean()), y])
neg = [[5, 5], [W - 6, 5], [5, H - 6], [W - 6, H - 6], [x0 // 2, (y0 + y1) // 2], [(x1 + W) // 2, (y0 + y1) // 2]]
pts = np.array(pos + neg, np.float32); lab = np.array([1] * len(pos) + [0] * len(neg))
pad = 6
masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab,
                                box=np.array([max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)]),
                                multimask_output=True)
m = masks[np.argmax(scores)].astype(bool)
print('sam scores', np.round(scores, 3), 'pos', pos)
region = ndi.binary_dilation(m, iterations=max(3, W // 300))   # SAM is coarse at twig tips: dilate a little

# keep only ink connected to the main tree, inside the SAM region
alpha = a_key * region
lbl, n = ndi.label(alpha > 0.35)
if n > 1:
    sizes = ndi.sum(np.ones_like(lbl), lbl, range(1, n + 1)); keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= max(30, 0.0005 * sizes.max())   # drop paper specks, keep detached twig bits
    alpha = alpha * ndi.binary_dilation(keep[lbl], iterations=2)

# carved cream lines inside thick trunk/limbs: fill holes of the closed thick-ink mask
s = W / 896.0
r = max(2, round(3 * s))     # closes carved lines up to ~2r px wide
R = max(4, round(7 * s))     # opening radius: twigs vanish, trunk + main limbs stay
dk = alpha > 0.5
cl = ndi.binary_closing(dk, structure=ndi.generate_binary_structure(2, 1), iterations=r)
thick = ndi.binary_opening(cl, structure=ndi.generate_binary_structure(2, 1), iterations=R)
thick = ndi.binary_erosion(thick, iterations=1)          # never reach the outer silhouette
cand = cl & thick & ~dk                                    # cream gaps enclosed by ink
# keep only long thin cuts surrounded by dense ink (trunk / main limbs), not twig-fork wedges in the crown
dens = ndi.uniform_filter(dk.astype(np.float32), size=6 * r + 1)
lbl2, n2 = ndi.label(cand, structure=np.ones((3, 3)))
carve = np.zeros_like(cand)
for i, sl in enumerate(ndi.find_objects(lbl2), 1):
    c = lbl2[sl] == i
    hgt, wid = c.shape; length = np.hypot(hgt, wid)
    if length >= 5 * r and dens[sl][c].mean() >= float(__import__('os').environ.get('DENS', '0.62')):
        carve[sl] |= c
# solid interior of trunk + main limbs: light ink grain and enclosed knots must stay opaque
R0 = max(3, round(4 * s))
core = ndi.binary_opening(dk, structure=ndi.generate_binary_structure(2, 1), iterations=R0)
core = ndi.binary_fill_holes(ndi.binary_closing(core, structure=ndi.generate_binary_structure(2, 1), iterations=r))
core = ndi.binary_erosion(core, iterations=1) & cl
carve = carve | (core & ~dk)
alpha = np.maximum(alpha, carve.astype(np.float32))
alpha = np.maximum(alpha, core.astype(np.float32))
# enclosed knots inside the trunk/limbs
m_ = alpha > 0.5; holes = ndi.binary_fill_holes(m_) & ~m_
near = ndi.binary_dilation(core, iterations=r)          # thick ink (trunk/limb body)
hl, hn = ndi.label(holes)
pad_ = 2 * r + 2
for i, sl in enumerate(ndi.find_objects(hl), 1):
    y0_, x0_ = max(0, sl[0].start - pad_), max(0, sl[1].start - pad_)
    sl2 = (slice(y0_, sl[0].stop + pad_), slice(x0_, sl[1].stop + pad_))
    c = hl[sl2] == i
    ring = ndi.binary_dilation(c, iterations=r) & ~c     # what surrounds this hole
    if near[sl2][ring].mean() > 0.9 and c.sum() < 80 * r * r:
        carve[sl2] |= c
alpha = np.maximum(alpha, carve.astype(np.float32))
print('carved px', int(carve.sum()), 'core px', int(core.sum()), 'r', r, 'R', R, 'R0', R0)

# de-fringe: un-premultiply the paper colour out of semi-transparent edge pixels
a3 = alpha[..., None]
rgb = np.where(a3 > 0.02, (im - (1 - a3) * paper) / np.maximum(a3, 0.02), im)
rgb = np.where(carve[..., None], im, np.clip(rgb, 0, 1))
filled = carve
out = np.dstack([rgb, alpha])
# crop to tree with margin, base on the bottom edge
ys, xs = np.where(alpha > 0.02)
cx0, cx1, cy0, cy1 = max(0, xs.min() - 4), min(W, xs.max() + 5), max(0, ys.min() - 4), ys.max() + 1
out = out[cy0:cy1, cx0:cx1]
Image.fromarray((out * 255 + 0.5).astype(np.uint8), 'RGBA').save(dst)
print('saved', dst, out.shape[1], 'x', out.shape[0], 'touches edges:', xs.min() <= 1, xs.max() >= W - 2, ys.min() <= 1)

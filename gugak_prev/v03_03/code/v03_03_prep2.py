# 03-2 prep step 2 (GPU, short): boat cutout with SAM 2.1 large, LaMa fill behind the boat, clean sky behind the mist (LaMa), mist alpha.
import sys, numpy as np, cv2, torch
D = 'C:/gl/v03/p03'; E = 'E:/gugak_tmp/v03_03'
base = np.load(f'{E}/base.npy'); H, W = base.shape[:2]; b8 = np.clip(base, 0, 255).astype(np.uint8)
YH = 421
# ---------------- boat: SAM box prompt + point prompts on hull/figure, background points on water
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
m = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', 'C:/Users/JAEHYUN/video-tools/sam2/checkpoints/sam2.1_hiera_large.pt', device='cuda')
p = SAM2ImagePredictor(m)
with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
    p.set_image(b8[..., ::-1].copy())
    box = np.array([1855, 598, 2112, 678], np.float32)
    pts = np.array([[1955, 640], [1960, 625], [2040, 640], [1900, 648], [2075, 632], [1960, 690], [1850, 690], [2100, 690]], np.float32)
    lb = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    mk, sc, _ = p.predict(point_coords=pts, point_labels=lb, box=box, multimask_output=True)
for i in range(len(sc)): print('boat mask', i, 'score', round(float(sc[i]), 3), 'area', int(mk[i].sum()))
del m, p; torch.cuda.empty_cache()
np.save(f'{E}/boat_sam.npy', mk.astype(bool))

# ---------------- LaMa
net = torch.jit.load('C:/Users/JAEHYUN/video-tools/lama/big-lama.pt', map_location='cuda').eval()
def lama(img, mask):
    h, w = mask.shape; ph = (8 - h % 8) % 8; pw = (8 - w % 8) % 8
    im = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode='reflect'); mk = np.pad(mask, ((0, ph), (0, pw)), mode='reflect')
    ti = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).cuda()
    tm = torch.from_numpy((mk > 0).astype(np.float32))[None, None].cuda()
    with torch.inference_mode(): o = net(ti, tm)
    return (o[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1][:h, :w]
# boat hole: chosen SAM mask dilated; water behind the boat at 1:1 in a local window (LaMa sees the ripple texture around)
bm = mk[int(sys.argv[1]) if len(sys.argv) > 1 else int(np.argmax(sc))].astype(bool)
hole = cv2.dilate(bm.astype(np.uint8), np.ones((13, 13), np.uint8))
# the painted reflection under the hull goes too (it is re-made from the moving boat)
hole[655:700, 1850:2110] |= (cv2.cvtColor(b8, cv2.COLOR_BGR2GRAY)[655:700, 1850:2110] < np.percentile(cv2.cvtColor(b8, cv2.COLOR_BGR2GRAY)[700:760, 1800:2160], 20)).astype(np.uint8)
hole = cv2.dilate(hole, np.ones((5, 5), np.uint8))
y0, y1, x0, x1 = 520, 800, 1700, 2300
fill = lama(b8[y0:y1, x0:x1], hole[y0:y1, x0:x1])
water = base.copy(); hm = hole[y0:y1, x0:x1, None] > 0
water[y0:y1, x0:x1] = np.where(hm, fill.astype(np.float32), base[y0:y1, x0:x1])
np.save(f'{E}/plate_noboat.npy', water); np.save(f'{E}/boat_mask.npy', bm); np.save(f'{E}/boat_hole.npy', hole > 0)
cv2.imwrite(f'{D}/noboat_crop.png', np.vstack([b8[540:760, 1780:2180], np.clip(water[540:760, 1780:2180], 0, 255).astype(np.uint8)]))
# ---------------- clean sky behind the mist: mask = mist (bright over the navy sky) above the horizon, minus the far shore + trees
g = cv2.cvtColor(b8, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
skyref = np.percentile(g[:230], 50)
mist = (g > skyref + 10) & (np.arange(H)[:, None] < YH)
mist = cv2.morphologyEx(mist.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
mist = cv2.dilate(mist, np.ones((25, 25), np.uint8)); mist[YH - 2:] = 0
# moon must stay: never in the mask
yy, xx = np.mgrid[:H, :W]; mist[(xx - 1092) ** 2 + (yy - 204) ** 2 < 95 ** 2] = 0
np.save(f'{E}/mistmask.npy', mist > 0)
SC = 0.5
cs = cv2.resize(water.clip(0, 255).astype(np.uint8)[:YH + 8], None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
ms = (cv2.resize(mist[:YH + 8].astype(np.float32), (cs.shape[1], cs.shape[0]), interpolation=cv2.INTER_AREA) > 0.01).astype(np.uint8)
sk = cv2.resize(lama(cs, ms), (W, YH + 8), interpolation=cv2.INTER_CUBIC).astype(np.float32)
np.save(f'{E}/sky_clean.npy', sk[:YH])
cv2.imwrite(f'{D}/sky_clean.jpg', np.vstack([b8[:YH], np.clip(sk[:YH], 0, 255).astype(np.uint8)])[::2, ::2])
print('done')

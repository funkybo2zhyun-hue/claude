# 03-2 prep step 3: periodic mist canvas (LaMa extension, P > W, nothing shown twice), moon circle, shore/tree keep mask, refined boat matte.
import numpy as np, cv2, torch, sys
D = 'C:/gl/v03/p03'; E = 'E:/gugak_tmp/v03_03'; YH = 421
base = np.load(f'{E}/base.npy'); H, W = base.shape[:2]; b8 = np.clip(base, 0, 255).astype(np.uint8)
# ---- moon: fit circle on the bright disc
g = cv2.cvtColor(b8, cv2.COLOR_BGR2GRAY)
roi = g[100:320, 980:1210]; m = (roi > (roi.max() * 0.5 + np.median(roi) * 0.5)).astype(np.uint8)
cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cnt, key=cv2.contourArea)
(mx, my), mr = cv2.minEnclosingCircle(c); mx += 980; my += 100
open(f'{E}/moon.txt', 'w').write(f'{mx:.1f} {my:.1f} {mr:.1f}'); print('moon', round(mx, 1), round(my, 1), round(mr, 1))
# ---- shore + trees: darker-than-mist structure right of x 2040 in rows 340..440 (static, kept from the plate)
lab = cv2.cvtColor(b8, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
loc = cv2.GaussianBlur(lab, (0, 0), 25)
sh = np.zeros((H, W), np.float32)
r = (slice(330, 460), slice(2040, W))
dk = np.clip((loc[r] - lab[r] - 2) / 10, 0, 1)
dk = cv2.morphologyEx(dk, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
sh[r] = cv2.GaussianBlur(dk, (0, 0), 6) * 1.6
# the shore strip itself (dark band just above the horizon on the right) fully kept
sh[400:YH + 2, 2060:W] = np.maximum(sh[400:YH + 2, 2060:W], 1.0)
sh = np.clip(cv2.GaussianBlur(sh, (0, 0), 8), 0, 1)
np.save(f'{E}/shore.npy', sh.astype(np.float16))
# ---- boat matte: SAM mask 2 (hull, rower, cabin, stern rail) + thin parts SAM missed (pole, mooring rope) by darkness against the water
bm = np.load(f'{E}/boat_sam.npy')[2]
L = base.mean(2).astype(np.float32)
waterL = cv2.GaussianBlur(cv2.dilate(L, np.ones((9, 9), np.uint8)), (0, 0), 4)      # local water level, thin dark lines ignored
band = cv2.dilate(bm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
for (x0_, y0_, x1_, y1_) in [(1930, 596, 1950, 660), (2080, 640, 2150, 690), (1840, 640, 1870, 668)]:   # pole, rope, bow tip
    band[y0_:y1_, x0_:x1_] = True
inner = cv2.erode(bm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
boatL = np.percentile(L[inner], 30)
soft = np.clip((waterL - L - 16) / np.maximum(waterL - boatL - 16, 8), 0, 1)   # 16: above weave + ripple darkness, so open water gets 0
soft = cv2.morphologyEx(soft, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
alpha = np.where(inner, 1.0, np.where(band, soft, 0.0)).astype(np.float32)
# above the gunwale the SAM mask also covers water seen between the rail bars and around the rower: use the darkness matte there
up_ = (np.arange(H)[:, None] < 640) & (np.arange(W)[None, :] > 2060) & inner
soft2 = np.clip((waterL - L - 10) / np.maximum(waterL - boatL - 10, 8), 0, 1)
alpha[up_] = soft2[up_]
# drop speckle: keep only matte pieces of real size (lines/hull), not weave noise
n_, lb_, st_, _ = cv2.connectedComponentsWithStats((alpha > 0.2).astype(np.uint8), connectivity=8)
big_ = np.zeros(n_, bool); big_[1:] = (np.maximum(st_[1:, 2], st_[1:, 3]) >= 14)
alpha *= cv2.dilate(big_[lb_].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
# mooring rope (faint line into the water at the stern): whole line in the matte, so no static piece is left behind
rb = (slice(640, 692), slice(2080, 2152))
Lb_ = cv2.GaussianBlur(L, (0, 0), 1.3); Lw_ = cv2.GaussianBlur(L, (0, 0), 8)
rs = np.clip((Lw_[rb] - Lb_[rb] - 4) / 8, 0, 1); rs = cv2.morphologyEx(rs, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
alpha[rb] = np.maximum(alpha[rb], rs)
alpha = cv2.GaussianBlur(alpha, (0, 0), 0.6)
np.save(f'{E}/boat_alpha.npy', alpha)
ys_, xs_ = np.nonzero(bm); wl = int(np.percentile(ys_, 97)); hx0, hx1 = xs_.min(), xs_.max(); print('boat waterline', wl, 'hull x', hx0, hx1)
# LaMa behind the boat: hole = matte + the painted dark reflection under the hull (re-made from the moving boat in the render)
hole = cv2.dilate((alpha > 0.03).astype(np.uint8), np.ones((9, 9), np.uint8)); hole[640:692, 2076:2156] = 1
refl = np.zeros_like(hole); cv2.ellipse(refl, (int((hx0 + hx1) / 2), wl + 6), (int((hx1 - hx0) / 2 + 10), 48), 0, 0, 180, 1, -1)
# plus every pixel clearly darker than the water around it under and beside the hull (the painted reflection/shadow)
wl_far = cv2.GaussianBlur(cv2.dilate(L, np.ones((25, 25), np.uint8)), (0, 0), 12)
sh_ = np.zeros_like(hole); sh_[wl - 4:wl + 70, hx0 - 60:hx1 + 60] = ((wl_far - L) > 22)[wl - 4:wl + 70, hx0 - 60:hx1 + 60]
refl = np.maximum(refl, cv2.dilate(sh_, np.ones((11, 11), np.uint8)))
hole = np.maximum(hole, refl); hole[:wl - 2] &= cv2.dilate((alpha > 0.03).astype(np.uint8), np.ones((9, 9), np.uint8))[:wl - 2]
net = torch.jit.load('C:/Users/JAEHYUN/video-tools/lama/big-lama.pt', map_location='cuda').eval()
def lama(img, mask):
    h, w = mask.shape; ph = (8 - h % 8) % 8; pw = (8 - w % 8) % 8
    im = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode='reflect'); mm = np.pad(mask, ((0, ph), (0, pw)), mode='reflect')
    ti = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).cuda()
    tm = torch.from_numpy((mm > 0).astype(np.float32))[None, None].cuda()
    with torch.inference_mode(): o = net(ti, tm)
    return (o[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1][:h, :w]
y0, y1, x0, x1 = 500, 840, 1640, 2360
fl = lama(b8[y0:y1, x0:x1], hole[y0:y1, x0:x1]).astype(np.float32)
water = base.copy(); hm = cv2.GaussianBlur(hole[y0:y1, x0:x1].astype(np.float32), (0, 0), 2)[..., None]
water[y0:y1, x0:x1] = base[y0:y1, x0:x1] * (1 - hm) + fl * hm
np.save(f'{E}/plate_noboat.npy', water)
v = base.copy(); v[alpha > 0.5] = v[alpha > 0.5] * 0.4 + np.array([0, 0, 255]) * 0.6
cv2.imwrite(f'{D}/boat_matte_crop.png', cv2.resize(np.vstack([b8[570:720, 1820:2160], np.clip(v[570:720, 1820:2160], 0, 255).astype(np.uint8), (np.repeat(alpha[570:720, 1820:2160, None], 3, 2) * 255).astype(np.uint8), np.clip(water[570:720, 1820:2160], 0, 255).astype(np.uint8)]), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))# ---- periodic mist canvas: [sky band 0..W | hole EXT | sky band 0..OV], LaMa links the right end back to the start
EXT, OV = 640, 420
P = W + EXT
can = np.zeros((YH, P + OV, 3), np.uint8); mk = np.zeros((YH, P + OV), np.uint8)
can[:, :W] = b8[:YH]; can[:, P:] = b8[:YH, :OV]; mk[:, W:P] = 1
# moon / shore / trees must not be carried by the mist texture: mask them too so LaMa replaces them by mist/sky
keep = (np.load(f'{E}/shore.npy')[:YH] > 0.05)
yy, xx = np.mgrid[:YH, :W]; keep |= (xx - mx) ** 2 + (yy - my) ** 2 < (mr + 12) ** 2
mk[:, :W] |= cv2.dilate(keep.astype(np.uint8), np.ones((15, 15), np.uint8))
kk = keep[:, :OV]; mk[:, P:] |= cv2.dilate(kk.astype(np.uint8), np.ones((15, 15), np.uint8))
net = torch.jit.load('C:/Users/JAEHYUN/video-tools/lama/big-lama.pt', map_location='cuda').eval()
def lama(img, mask):
    h, w = mask.shape; ph = (8 - h % 8) % 8; pw = (8 - w % 8) % 8
    im = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode='reflect'); mm = np.pad(mask, ((0, ph), (0, pw)), mode='reflect')
    ti = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float().div(255).cuda()
    tm = torch.from_numpy((mm > 0).astype(np.float32))[None, None].cuda()
    with torch.inference_mode(): o = net(ti, tm)
    return (o[0].permute(1, 2, 0).clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1][:h, :w]
SC = 0.5
cs = cv2.resize(can, None, fx=SC, fy=SC, interpolation=cv2.INTER_AREA)
ms = (cv2.resize(mk.astype(np.float32), (cs.shape[1], cs.shape[0]), interpolation=cv2.INTER_AREA) > 0.01).astype(np.uint8)
o = cv2.resize(lama(cs, ms), (P + OV, YH), interpolation=cv2.INTER_CUBIC)
res = np.where(mk[..., None] > 0, o, can).astype(np.float32)
w = (np.arange(OV) / (OV - 1))[None, :, None]
Sx = res[:, :P].copy(); Sx[:, :OV] = res[:, P:P + OV] * (1 - w) + res[:, :OV] * w
np.save(f'{E}/mist_ext.npy', Sx.astype(np.float16))
cv2.imwrite(f'{D}/mist_ext_wrap.jpg', np.clip(np.hstack([Sx, Sx])[:, P - 1400:P + 900], 0, 255).astype(np.uint8)[::2, ::2])
cv2.imwrite(f'{D}/mist_ext.jpg', np.clip(Sx, 0, 255).astype(np.uint8)[::2, ::2])
print('mist canvas P', P)

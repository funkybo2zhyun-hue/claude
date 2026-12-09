import os as _os; GL = _os.environ.get('GL', 'C:/gl')
# v03 03-2 달빛강 loop. T = 5400 (90 s @ 60 fps); every motion has an integer number of cycles per T, so frame T == frame 0.
# Elements: sky (static, clean), mist bank (3 height layers, texture drifting left inside the painted bank's envelope),
# moon (static disc + soft halo breath), far shore + trees (static), water (glints twinkle each on its own, swell bands roll toward
# the viewer, ripple warp grows with nearness), boat + rower (bob, roll, slow sway in place), boat reflection (ripple-broken), wake rings.
# Silk weave and the 3 screen-panel seams are static layers put back on top of every frame.
# usage: python v03_03_render.py out.mkv|- start end
import cv2, numpy as np, subprocess, sys, os
sys.path.insert(0, 'C:/gl/code_pc'); from v03_03_seamfix import fix as _seamfix   # v03b
E = 'E:/gugak_tmp/v03_03'; T = 5400; YH = 421
out = sys.argv[1]; n0 = int(sys.argv[2]); n1 = int(sys.argv[3])
base = _seamfix(np.load(f'{E}/base.npy')); H, W = base.shape[:2]
weave = np.load(f'{E}/weave.npy').astype(np.float32); seam = np.load(f'{E}/seamadd.npy').astype(np.float32)
pw = _seamfix(np.load(f'{E}/plate_noboat.npy'))
def _clean_fill(pw):
    # LaMa left faint dark smudges where the figure/cabin were (above the waterline); lift any pixel there that is darker than its surroundings
    a2 = np.load(f'{E}/boat_a2.npy'); zone = cv2.dilate((a2 > 0.02).astype(np.uint8), np.ones((19, 19), np.uint8)).astype(bool); zone[668:] = False
    L = pw.mean(2); ref = cv2.GaussianBlur(L, (0, 0), 7)
    lift = np.clip(ref - L - 2.0, 0, None) * zone
    pw = pw + lift[..., None]
    # plate defect: a lighter, wobbly-edged strip on the left frame edge (x<30, rows ~470-680) with an orange fleck; level it to the
    # water just right of it, keeping its own fine texture (weave) so it does not read as a flat patch
    y0, y1 = 440, 700; sub = pw[y0:y1, :52].copy()
    ref = cv2.GaussianBlur(sub[:, 34:48].mean(1, keepdims=True), (0, 0), 2)
    hp = np.clip(sub - cv2.GaussianBlur(sub, (0, 0), 0.8), -12, 12)   # weave band only (the strip's wobbly outline is coarser)
    wx = np.clip((np.arange(52) - 28) / 12.0, 0, 1)[None, :, None]
    yy_ = np.arange(y1 - y0); wy = np.clip(np.minimum(yy_ / 15.0, (y1 - y0 - 1 - yy_) / 15.0), 0, 1)[:, None, None]
    k = (1 - wx) * wy
    pw[y0:y1, :52] = sub * (1 - k) + (ref[:, :, None] if ref.ndim == 2 else ref) * k + hp * k
    return pw
pw = _clean_fill(pw)
CACHE = f'{E}/cache_b.npz'   # v03b: layers rebuilt from the seam-free base
yy, xx = np.mgrid[:H, :W].astype(np.float32)
MX, MY, MR = [float(v) for v in open(f'{E}/moon.txt').read().split()]
def build():
    C = {}
    # ---------- mist: alpha against the clean sky, colour per row
    S = np.load(f'{E}/sky_clean.npy').astype(np.float32); S = _seamfix(S, (0, S.shape[0])) if S.shape[1] == W else S
    I = base[:YH]; mm = np.load(f'{E}/mistmask.npy')[:YH]
    L = I.mean(2)
    Mc = np.zeros((YH, 3), np.float32)
    for y in range(YH):
        k = mm[y] & (L[y] > np.percentile(L[y][mm[y]], 70) if mm[y].sum() > 50 else False) if mm[y].sum() > 50 else None
        Mc[y] = np.percentile(I[y][k], 90, axis=0) if k is not None and k.sum() > 10 else (Mc[y - 1] if y else I[y].max(0))
    Mc = cv2.GaussianBlur(Mc[:, None, :], (1, 0), sigmaX=0, sigmaY=6)[:, 0, :]
    MS = Mc[:, None, :] - S
    al = np.clip(((I - S) * MS).sum(2) / np.maximum((MS * MS).sum(2), 25.0), 0, 1)
    al = al * cv2.GaussianBlur(mm.astype(np.float32), (0, 0), 4)
    al = cv2.GaussianBlur(al, (0, 0), 3)            # smooth density: the fine painted grain stays in the static residual, so a thinning bank shows no speckle
    res = I - (S + al[..., None] * MS)
    print('mist alpha max', al.max().round(2), 'residual abs p99', np.percentile(np.abs(res), 99).round(1))
    # moving density for the painted mist: periodic smooth noise per height layer, period longer than the screen (nothing shown twice),
    # translated by whole periods per T. alpha_t = alpha_painted * (0.5 + noise): the painted bank keeps its shape, its density drifts left.
    def pnoise(Wt, sx, sy, seed):
        r = np.random.default_rng(seed).standard_normal((YH, Wt)).astype(np.float32)
        fy = np.fft.fftfreq(YH)[:, None]; fx = np.fft.fftfreq(Wt)[None, :]
        k = np.exp(-2 * (np.pi ** 2) * ((fx * sx) ** 2 + (fy * sy) ** 2))
        n = np.real(np.fft.ifft2(np.fft.fft2(r) * k)); n = (n - n.mean()) / (n.std() * 3.2) + 0.5
        return np.clip(n, 0, 1).astype(np.float32)
    NZ = [pnoise(2700, 110, 14, 7), pnoise(3300, 150, 18, 8), pnoise(3600, 90, 9, 9)]   # 1 lap each per T: 30 / 37 / 40 px/s
    C['nz0'], C['nz1'], C['nz2'] = NZ
    tau = np.zeros(1, np.float32); Env = al.astype(np.float32); P = 0    # height layers (soft): far 230-320, mid 300-385, near 365-421
    y = np.arange(YH, dtype=np.float32)
    def tri(a, b, c): return np.clip(np.minimum((y - a) / (b - a), (c - y) / (c - b)), 0, 1)
    WL = np.stack([tri(180, 270, 340), tri(280, 340, 395), tri(355, 405, 470)], 0); WL[0] += (WL.sum(0) < 1e-3) * (y < 300); WL[2] += (WL.sum(0) < 1e-3); WL /= np.maximum(WL.sum(0, keepdims=True), 1e-3)
    # static keep: moon disc + far shore and trees (soft)
    K = np.zeros((H, W), np.float32)
    cv2.circle(K, (int(MX), int(MY)), int(MR + 6), 1.0, -1)
    shore = np.load(f'{E}/shore.npy').astype(np.float32); shore = _seamfix(shore) if shore.ndim == 3 and shore.shape[:2] == (H, W) else shore
    K = np.maximum(K, shore); K = cv2.GaussianBlur(K, (0, 0), 3)
    # ---------- water: glints = bright strokes over the local dark water
    Wt = pw.copy(); Lw = Wt.mean(2)
    # silk weave on the dark water: the finest band (sigma 1.1 high-pass) is lifted off and laid back unwarped, so the weave does not
    # swirl with the ripple warp. Kept in the moving layer over glints (they twinkle; a static copy would leave their outlines behind).
    Ls = cv2.GaussianBlur(Lw, (0, 0), 1.5)                      # weave-free luminance for finding the real glints
    hl0 = np.clip((Ls - cv2.GaussianBlur(cv2.erode(Ls, np.ones((11, 11), np.uint8)), (0, 0), 6) - 8) / 22, 0, 1)
    glz = cv2.GaussianBlur(cv2.dilate((hl0 > 0.25).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32), (0, 0), 3.0)   # glints plus the ink lines between them
    rows = np.clip((np.arange(H, dtype=np.float32) - (YH + 2)) / 6.0, 0, 1)[:, None]
    HPs = (Wt - cv2.GaussianBlur(Wt, (0, 0), 1.1)) * ((1 - glz) * rows)[..., None]   # glint fields stay whole in the moving layer (their ink edges must move with them)
    Wt = Wt - HPs; Lw = Wt.mean(2); C['HPs'] = HPs.astype(np.float32)
    print('static weave on water rms', round(float(HPs[YH:].std()), 2))
    # glints are found and lifted on a weave-free copy (sigma 0.8); the 1-px weave stays in R, so a dimmed glint keeps its silk texture
    Wl = cv2.GaussianBlur(Wt, (0, 0), 0.8); Ll = Wl.mean(2)
    bgL = cv2.GaussianBlur(cv2.erode(Ll, np.ones((11, 11), np.uint8)), (0, 0), 6)
    hl = np.clip((Ll - bgL - 8) / 22, 0, 1); hl[:YH + 2] = 0
    # a dimmed glint must sink to the level of the water around it (not to the local minimum, which leaves a dark hole and a bright rim):
    # Bw = normalised blur of the glint-free water; G takes the whole lift above it inside a slightly grown glint mask
    gm = cv2.dilate((hl > 0.03).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    m0 = 1 - gm; m0[:YH + 2] = 1
    Bw = cv2.GaussianBlur(Wl * m0[..., None], (0, 0), 7) / np.maximum(cv2.GaussianBlur(m0, (0, 0), 7), 1e-3)[..., None]
    _far = cv2.GaussianBlur(cv2.erode(Wt, np.ones((11, 11), np.uint8)), (0, 0), 6)
    _w = np.clip(cv2.GaussianBlur(m0, (0, 0), 7) / 0.08, 0, 1)[..., None]    # inside very dense glint fields fall back to the eroded floor
    bgc = Bw * _w + _far * (1 - _w)
    hl2 = cv2.GaussianBlur(gm, (0, 0), 1.0)
    G = (Wt - bgc) * hl2[..., None]; R = Wt - bgc - G          # signed: the ink lines between strokes belong to the glint and fade with it (no outline left behind)
    # twinkle units = the individual glint strokes (hl > 0.25); each grown-mask pixel joins its nearest stroke, so a glint dims as one piece
    n, lab, st, _ = cv2.connectedComponentsWithStats((hl > 0.25).astype(np.uint8), connectivity=8)
    _d, _li = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    _ys, _xs = np.nonzero(lab > 0); _map = np.zeros(_li.max() + 1, np.int32)
    _zi = _li[_ys, _xs]; _map[_zi] = lab[_ys, _xs]
    lab = np.where((gm > 0) & (lab == 0) & (_d < 8), _map[_li], lab)
    lab[:YH + 2] = 0
    rg = np.random.default_rng(32)
    area = st[:, 4]
    big = area > 2500; big[0] = False                # label 0 = not a glint
    nc = rg.integers(16, 49, n).astype(np.float32)          # 16..48 twinkles per 90 s = 1.9..5.6 s
    ph = rg.uniform(0, 1, n).astype(np.float32)
    dep = rg.uniform(0.55, 0.95, n).astype(np.float32)
    dep[big] = 0; dep[0] = 0
    print('glint blobs', n - 1, 'big (glade, cell twinkle)', int(big[1:].sum()))
    # the lit glade is one continuous painted field: it twinkles by cells (jittered, elongated, smaller toward the horizon),
    # each cell its own integer cycles per T
    rs = np.random.default_rng(77); sy = 3                      # anisotropy: cells ~3x wider than tall
    seeds = np.zeros(((H - YH) * sy, W), np.uint8); y = 0.0
    while y < H - YH:
        dn_ = y / (H - YH); cw = 9 + 26 * dn_; ch = 3 + 8 * dn_
        for x in np.arange(rs.uniform(0, cw), W, cw):
            yj = int(min((y + rs.uniform(0, ch)) * sy, (H - YH) * sy - 1)); xj = int(min(x + rs.uniform(-0.3, 0.3) * cw, W - 1))
            seeds[yj, max(xj, 0)] = 1
        y += ch
    # cells grow from the seeds by watershed over the painting itself (relief = darkness), so cell borders run along the dark ink gaps
    # between strokes: a stroke dims or flashes as a whole, like a real sparkle, instead of a soft blob crossing several strokes
    sy_, sx_ = np.nonzero(seeds); sy_ = sy_ // sy
    mk = np.zeros((H - YH, W), np.int32); mk[sy_, sx_] = np.arange(1, len(sy_) + 1)
    relief = np.clip(255 - cv2.GaussianBlur(Ll[YH:], (0, 0), 0.7), 0, 255).astype(np.uint8)
    cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), mk)
    bd = mk <= 0; mk[bd] = cv2.dilate(np.where(bd, 0, mk).astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)[bd]
    vlab = np.zeros((H, W), np.int32); vlab[YH:] = np.maximum(mk, 0)
    nv = int(vlab.max()) + 1
    vnc = rs.integers(16, 49, nv).astype(np.float32); vph = rs.uniform(0, 1, nv).astype(np.float32); vdep = rs.uniform(0.5, 0.95, nv).astype(np.float32)
    bigm = cv2.GaussianBlur(big[lab].astype(np.float32), (0, 0), 1.5)
    print('glade cells', nv)
    # in the glade only the bright strokes twinkle; the dark gaps between them stay put (signed lift would haze the gaps when a cell dims)
    G = ((Wt - bgc) * (1 - bigm)[..., None] + np.maximum(Wt - bgc, 0) * bigm[..., None]) * hl2[..., None]; R = Wt - bgc - G
    # the solid moon column near the horizon (too bright to have a local floor, so no glint mask): half its light rides the swell bands only
    Cm = np.clip((Ll - 165) / 30, 0, 1) * (1 - hl2); Cm[:YH + 2] = 0; Cm = cv2.GaussianBlur(Cm, (0, 0), 2)
    Gc = 0.5 * Wt * Cm[..., None]; G = G + Gc; R = R - Gc
    print('moon column px', int((Cm > 0.5).sum()))
    C.update(vlab=vlab, vnc=vnc, vph=vph, vdep=vdep, bigm=bigm)
    C.update(Mc=Mc, al=al, res=res, tau=tau, Env=Env, WL=WL, K=K, S=S, bgc=bgc, G=G, R=R, lab=lab.astype(np.int32), nc=nc, ph=ph, dep=dep, P=np.int32(P))
    # ---------- boat RGBA (refined matte) and reflection source
    bm = np.load(f'{E}/boat_alpha.npy').astype(np.float32)
    C.update(ba=bm)
    np.savez(CACHE, **C)
if not os.path.exists(CACHE) or os.environ.get('REBUILD') == '1': build()
Z = dict(np.load(CACHE)); NZ = [Z['nz0'], Z['nz1'], Z['nz2']]
S, Mc, res, tau, Env, WL, K = Z['S'], Z['Mc'], Z['res'], Z['tau'], Z['Env'], Z['WL'], Z['K']
bgc, G, R, lab, nc, ph, dep = Z['bgc'], Z['G'], Z['R'], Z['lab'], Z['nc'], Z['ph'], Z['dep']; HPs = Z['HPs']
vlab, vnc, vph, vdep, bigm = Z['vlab'], Z['vnc'], Z['vph'], Z['vdep'], Z['bigm']
ba = np.load(f'{E}/boat_a2.npy'); BPM = np.load(f'{E}/boat_pm2.npy')   # difference-key matte v2 (prep5)
# boat box and pivot
ys_, xs_ = np.nonzero(ba > 0.02); BY0, BY1, BX0, BX1 = ys_.min() - 30, ys_.max() + 40, xs_.min() - 40, xs_.max() + 40
BOX = (BY0, BY1, BX0, BX1)
bw = BPM[BY0:BY1, BX0:BX1]; bA = ba[BY0:BY1, BX0:BX1]
_sy = np.nonzero(np.load(f'{E}/boat_sam.npy')[2])[0]; WLINE = float(np.percentile(_sy, 97))            # waterline ~ lowest hull row
PIV = (float(np.median(xs_)) - BX0, WLINE - BY0)
# painted reflection as a darkening ratio: plate vs boat-free fill, only on water below the hull (not under the matte)
_pl = base[BY0:BY1, BX0:BX1].mean(2); _nb = np.clip(pw[BY0:BY1, BX0:BX1], 0, 255).mean(2)
RF = np.clip((_pl + 4) / (_nb + 4), 0.25, 1.0).astype(np.float32)
_rr = np.arange(BY1 - BY0)[:, None]
_m = bA > 0.05
for _y in range(RF.shape[0] - 2, -1, -1): RF[_y] = np.where(_m[_y], RF[_y + 1], RF[_y])     # under the hull's own pixels, carry the reflection up from the first clear row
RF = np.where(_rr < PIV[1] - 8, 1.0, RF).astype(np.float32)
# only the painted reflection right under the hull (not every place the fill came out lighter than the plate)
_z = np.zeros_like(RF); _z[int(PIV[1]) - 8:int(PIV[1]) + 55, max(1865 - BX0 - 10, 0):2101 - BX0 + 10] = 1; _z = cv2.GaussianBlur(_z, (0, 0), 9)
RF = (1 - (1 - RF) * _z).astype(np.float32)
# the static panel seam at x=1992 crosses the hull; its line profile there was measured through the dark hull, so replace those rows
seam[560:720, 1986:1999] = np.median(np.concatenate([seam[470:560, 1986:1999], seam[720:820, 1986:1999]]), axis=0)
RF = 1 - cv2.GaussianBlur(1 - RF, (0, 0), 1.5)
RFD = np.clip((_rr - PIV[1]) / 12.0, 0, 1).astype(np.float32)       # ripple grows below the waterline, none at the hull
LAPS = [1, 1, 1]
# water geometry: distance below horizon
d = np.clip(yy - YH, 0, None); dn = d / (H - YH)
# wave phase coordinate: local wavelength lam(d) = 160 px at the front row, shrinking toward the horizon (0.3x); g = integral of 1/lam
LAMF = 160.0; Zp = -(H - YH) / (LAMF * 0.7) * np.log(0.3 + 0.7 * d / (H - YH))   # +ve, falls toward the viewer
def moon_halo():
    m = np.zeros((H, W), np.float32); cv2.circle(m, (int(MX), int(MY)), int(MR), 1.0, -1, lineType=cv2.LINE_AA)
    src = base * m[..., None]
    return cv2.GaussianBlur(src, (0, 0), 38), cv2.GaussianBlur(src, (0, 0), 110)
HA, HB = moon_halo()
def grade(x):
    l = x.max(2, keepdims=True); k = np.where(l > 215, (215 + 21 * (1 - np.exp(-(l - 215) / 21))) / np.maximum(l, 1), 1.0); return x * k   # soft knee from 215: never above 236
XS = np.arange(W, dtype=np.float32)
def frame(f):
    t = (f % T) / T; tp = 2 * np.pi * t
    fr = base.copy()
    # ---- sky + mist
    a = np.zeros((YH, W), np.float32)
    for i, lp in enumerate(LAPS):
        nz = NZ[i]; Pn = nz.shape[1]
        u = (XS + lp * Pn * t) % Pn; i0 = np.floor(u).astype(np.int32); fx = (u - i0)[None, :]; i1 = (i0 + 1) % Pn
        a += WL[i][:, None] * (nz[:, i0] * (1 - fx) + nz[:, i1] * fx)
    a = np.clip(Env * (1 + 2.0 * (a - 0.5)), 0, 1)                 # density swings ~+-60% around the painted bank as the noise drifts
    sky = S + a[..., None] * (Mc[:, None, :] - S) + res          # res = painted detail the alpha model does not carry (static); at density 1 this is the plate
    k = K[:YH, :, None]; fr[:YH] = sky * (1 - k) + base[:YH] * k
    br = 1 + 0.30 * np.sin(2 * tp * 2 + 0.7)                     # halo breath, 2 cycles per T (45 s)
    fr += (HA * 0.20 + HB * 0.11) * br
    # ---- water
    s1 = np.sin(2 * np.pi * (Zp * 1.0 + 45 * t))                 # swell crests roll toward the viewer (Zp falls as rows come nearer): 45 per T = 2 s
    s2 = np.sin(2 * np.pi * (Zp * 2.3 + XS[None, :] / 700.0 + 67 * t) + 1.3)
    gain_b = 1 + 0.22 * s1 + 0.10 * s2
    tw = 0.5 + 0.5 * np.sin(2 * np.pi * (nc * t + ph))           # per-glint twinkle
    gl = np.minimum(1 + dep * 2.2 * (tw ** 3 - 0.3125), 1.6)    # mean ~1 (plate brightness on average): long low dips, short flashes
    vtw = 0.5 + 0.5 * np.sin(2 * np.pi * (vnc * t + vph))
    vg = 1 + vdep * 1.2 * (vtw ** 3 - 0.3125)
    gv = cv2.GaussianBlur(vg[vlab], (0, 0), 0.8)
    gmap = (gl[lab] * (1 - bigm) + gv * bigm) * gain_b
    if os.environ.get('NOMOD') == 'g': gmap = np.ones_like(gmap)
    wat = (bgc + R) * (1 + 0.07 * s1)[..., None] + G * gmap[..., None]   # broad swell crests also catch a little sky light
    A = 0.4 + 5.5 * dn ** 1.3
    dy = A * (0.75 * np.sin(2 * np.pi * (Zp * 1.6 + 45 * t) + 0.4) + 0.25 * np.sin(2 * np.pi * (XS[None, :] / 230.0 + Zp * 3.1 + 90 * t)))
    dx = (0.3 + 3.0 * dn) * np.sin(2 * np.pi * (Zp * 2.0 - XS[None, :] / 520.0 + 45 * t) + 2.0)
    if os.environ.get('NOMOD') == 'w': dx = dx * 0; dy = dy * 0
    mx = (xx + dx).astype(np.float32); my = np.maximum(yy + dy, YH).astype(np.float32)
    ww = cv2.remap(wat, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)   # mirror at the frame edges (replicate smeared the bottom rows into streaks)
    fr[YH:] = ww[YH:] + HPs[YH:]
    # ---- boat: bob 30/T (3 s), roll same frequency lagging, slow sway 9/T
    by = 4.5 * np.sin(2 * np.pi * 30 * t); rol = 1.4 * np.sin(2 * np.pi * 30 * t - 1.1) + 0.5 * np.sin(2 * np.pi * 9 * t)
    bx = 3.0 * np.sin(2 * np.pi * 9 * t + 0.5)
    M = cv2.getRotationMatrix2D(PIV, rol, 1.0); M[0, 2] += bx; M[1, 2] += by
    h_, w_ = bA.shape
    pm = np.maximum(cv2.warpAffine(bw, M, (w_, h_), flags=cv2.INTER_LANCZOS4), 0); pa = np.clip(cv2.warpAffine(bA, M, (w_, h_), flags=cv2.INTER_CUBIC), 0, 1)
    y0, y1, x0, x1 = BOX
    reg = fr[y0:y1, x0:x1]
    # reflection: the painted dark reflection under the hull (plate / boat-free fill ratio), carried with the boat and ripple-broken
    rows = np.arange(h_, dtype=np.float32)
    rdx = 2.0 * np.sin(2 * np.pi * (rows / 6.5 + 60 * t))[:, None] + 1.0 * np.sin(2 * np.pi * (rows / 2.9 - 90 * t))[:, None]
    mxr = (np.arange(w_, dtype=np.float32)[None, :] - bx + rdx * RFD).astype(np.float32); myr = np.repeat(rows[:, None] - by, w_, 1).astype(np.float32)
    rf = cv2.remap(RF, mxr, myr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    reg[:] = reg * rf[..., None]
    # wake rings from the hull, 3 staggered, one per bob cycle each, faint warm highlight on the water
    cx, cy = PIV[0] + bx, PIV[1] + by + 4
    ring = np.zeros((h_, w_), np.float32)
    for k_ in range(3):
        q = (30 * t + k_ / 3.0) % 1.0
        rx = 125 + 95 * q; ry = 9 + 10 * q
        cv2.ellipse(ring, (int(cx * 4), int(cy * 4)), (int(rx * 4), int(ry * 4)), 0, 0, 180, float(3.2 * q * (1 - q) ** 1.5), 2 * 4, cv2.LINE_AA, 2)
    ring = cv2.GaussianBlur(ring, (0, 0), 1.0)
    reg[:] = reg + ring[..., None] * np.array([9, 13, 17], np.float32)
    reg[:] = reg * (1 - pa[..., None]) + pm
    # ---- static layers on top
    fr = fr + weave   # v03_03b (재현 12/9): panel seam lines removed -- no seam overlay; base is the seam-cleaned plate
    return np.clip(grade(fr), 0, 255).astype(np.uint8)
ff = None
if out != '-':
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '60', '-i', '-', '-c:v', 'ffv1', '-level', '3', '-threads', '1', out], stdin=subprocess.PIPE)
for f in range(n0, n1):
    o = frame(f)
    if ff: ff.stdin.write(o.tobytes())
    else: cv2.imwrite(os.environ.get('FOUT', f'{E}/f') + f'{f:05d}.png', o)
if ff: ff.stdin.close(); ff.wait()

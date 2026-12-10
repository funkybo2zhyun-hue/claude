# 하늘을 달리다 v06: RIFE 60fps cloud + depth map -> depth-layered graphic cloud, 03 sun (volumetric light scattering) / 07 run
# usage: CLOUD=... DEPTH=... python v06.py sun|run OUT [NF] [F0] [PNGDIR]
import sys, os, subprocess, time, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stars as S
W, H, FPS, L = 2640, 960, 60, 12.0
NTOT = int(L * FPS)
MODE = sys.argv[1]; OUT = sys.argv[2]
NF = int(sys.argv[3]) if len(sys.argv) > 3 else NTOT
F0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
PNG = sys.argv[5] if len(sys.argv) > 5 else ''
FF = os.environ.get('FFMPEG', 'ffmpeg')
CLOUD = os.environ['CLOUD']; DEPTH = os.environ.get('DEPTH', '')
CH = 720; CY = H - CH
VF = f'crop=3520:960:64:0,scale={W}:{CH}:flags=lanczos'      # 3648 crop -> same framing as v05 (x720 of 4608 scale)

def reader(path, gray=False):
    c = 1 if gray else 3
    p = subprocess.Popen([FF, '-v', 'error', '-i', path, '-vf', VF + (',format=gray' if gray else ''), '-f', 'rawvideo',
                          '-pix_fmt', 'gray' if gray else 'rgb24', '-'], stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = W * CH * c
    def rd():
        b = p.stdout.read(n)
        if len(b) != n: return None
        a = np.frombuffer(b, np.uint8).reshape(CH, W, c).astype(np.float32) / 255
        return a[..., 0] if gray else a
    return rd
_r0 = reader(CLOUD)(); P1, P2 = np.percentile(_r0 @ np.array([.299, .587, .114], np.float32), [35, 99.6])
rc = reader(CLOUD); rdp = reader(DEPTH, True) if DEPTH else None
for _ in range(F0):
    rc();  rdp and rdp()

REF = [(0, (0x17, 0x12, 0x28)), (0.3, (0x5e, 0x48, 0x95)), (0.5, (0x7d, 0x67, 0xc0)), (0.68, (0x98, 0x84, 0xe2)), (0.85, (0xaf, 0xb0, 0xea)), (1, (0xd0, 0xd0, 0xf4))]
bpA = np.array([q[0] for q in REF]); cA = np.array([q[1] for q in REF], np.float32) / 255
LUTA = np.stack([np.interp(np.linspace(0, 1, 1024), bpA, cA[:, k]) for k in range(3)], 1).astype(np.float32)
TOPF = np.clip(np.arange(CH, dtype=np.float32) / (CH * 0.16), 0, 1)[:, None] ** 1.5
FARC = np.array([0.36, 0.30, 0.62], np.float32)          # aerial-perspective colour for far cloud
YW = np.array([.299, .587, .114], np.float32)
DLO = DHI = None

def grade(rgb, dep):
    """style A soft volume + depth layering. returns colour, alpha, haze, depth(0 far..1 near), 2D edge normal"""
    Y = rgb @ YW
    n = np.clip((Y - P1) / (P2 - P1), 0, 1).astype(np.float32)
    a = np.clip(n / 0.30, 0, 1) ** 2.0 * TOPF
    sm = n
    for _ in range(3): sm = cv2.bilateralFilter(sm, 0, 0.12, 9)
    sm = cv2.GaussianBlur(sm, (0, 0), 2.2)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 7)
    a = np.maximum(a, cv2.GaussianBlur(a, (0, 0), 22) * 0.55)
    if dep is None:          # dev proxy only (PC uses Video Depth Anything Small)
        dep = cv2.GaussianBlur(n, (0, 0), 25) * 0.6 + np.linspace(0.1, 0.5, CH, dtype=np.float32)[:, None]
    d = cv2.GaussianBlur(dep, (0, 0), 3)
    global DLO, DHI
    if DLO is None:                    # fixed once (first frame) -> no per-frame re-normalisation flicker
        DLO, DHI = np.percentile(d[a > 0.3], [5, 95])
    lo, hi = DLO, DHI
    dz = np.clip((d - lo) / (hi - lo + 1e-4), 0, 1).astype(np.float32)
    far = (1 - dz) ** 1.4
    # near masses: more contrast, crisper; far masses: flatter, softer, pushed toward lavender-indigo air
    smb = cv2.GaussianBlur(sm, (0, 0), 5)
    sm2 = smb + (sm - smb) * (0.55 + 0.9 * dz)
    sm2 = 0.5 + (sm2 - 0.5) * (0.92 + 0.2 * dz)
    col = LUTA[(np.clip(sm2, 0, 1) ** 1.5 * 1023).astype(np.int32)]
    col = col * (1 - 0.25 * far[..., None]) + FARC * (0.25 * far[..., None]) * (0.6 + 0.6 * sm2[..., None])
    hi_ = np.clip((col.mean(2) - 0.75) / 0.25, 0, 1)[..., None] * col
    col = np.clip(col + cv2.GaussianBlur(hi_, (0, 0), 25) * 0.6, 0, 1)
    a = a * (0.86 + 0.14 * dz)
    haze = (cv2.GaussianBlur(a, (0, 0), 45) * 0.35 * (1 - a))[..., None] * np.array([.30, .24, .55], np.float32)
    a = a.astype(np.float32); col = col.astype(np.float32)
    ab = cv2.GaussianBlur(a, (0, 0), 6)
    gx = cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=3)
    return col, a, haze, dz, gx, gy

grade(_r0, reader(DEPTH, True)() if DEPTH else None)   # sets depth normalisation from frame 0 for every chunk
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
h2, w2 = H // 2, W // 2
def up(a, w=W, h=H): return cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
def blur(a, s): return up(cv2.GaussianBlur(cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA), (0, 0), s / 2)) if s > 6 else cv2.GaussianBlur(a, (0, 0), s)
def env(x): return np.sin(np.pi * np.clip(x, 0, 1)) ** 2
LAV = np.array([0.80, 0.74, 1.0], np.float32)
T = S.Twinkle(L)

def silver(a, gx, gy, dz, LX, LY, k, prox):
    """silver lining: cloud edges whose outward normal faces the light glow; thin + far edges transmit more"""
    gm = np.sqrt(gx * gx + gy * gy) + 1e-5
    ox, oy = -gx / gm, -gy / gm                          # outward normal (alpha decreasing)
    lx, ly = LX - xx[CY:], LY - yy[CY:]; lm = np.sqrt(lx * lx + ly * ly) + 1e-3
    face = np.clip((ox * lx + oy * ly) / lm, 0, 1) ** 1.5
    edge = np.clip(gm / 0.12, 0, 1)
    thin = np.clip(1 - a, 0, 1) * 0.5 + 0.5
    r = edge * face * thin * prox * (0.65 + 0.35 * (1 - dz)) * k
    return cv2.GaussianBlur(r, (0, 0), 2.0) + blur(np.pad(r, ((CY, 0), (0, 0))), 12)[CY:] * 0.35

def radial_scatter(src, cx, cy, passes=((0.06, 8), (0.18, 8), (0.45, 8)), decay=0.965):
    """screen-space volumetric light scattering (crepuscular rays) toward (cx,cy) in src pixel coords"""
    h, w = src.shape; y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    out = src.copy()
    for span, ns in passes:
        acc = np.zeros_like(out); wt = 0
        for s in range(ns):
            f = 1 - span * s / ns
            mx = cx + (x - cx) * f; my = cy + (y - cy) * f
            ww = decay ** s
            acc += cv2.remap(out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * ww; wt += ww
        out = acc / wt
    return out

# ---------------- SUN ----------------
if MODE == 'sun':
    SX, SY = W / 2, H * 0.60
    rr = np.sqrt((xx - SX) ** 2 + (yy - SY) ** 2)
    starmask = np.clip(rr / 900, 0.25, 1)
    prox = np.exp(-(((xx - SX) / 820) ** 2 + ((yy - SY) / 480) ** 2))[CY:]
    base_glow = np.exp(-(((xx - W / 2) / 900) ** 2 + ((yy - H * 0.68) / 170) ** 2))[..., None] * np.array([0.20, 0.15, 0.36], np.float32)
    band = np.exp(-((yy - SY) / 40) ** 2 - (np.abs(xx - SX) / 1500) ** 2)
    q = 4; wq, hq = W // q, H // q
    yq, xq = np.mgrid[0:hq, 0:wq].astype(np.float32); sxq, syq = SX / q, SY / q
    thq = np.arctan2(yq - syq, xq - sxq); rq = np.sqrt((xq - sxq) ** 2 + (yq - syq) ** 2)
    # light source behind the cloud: core + glow, modulated by slow per-angle lobes (each lobe its own speed/phase,
    # integer cycles per loop) so every shaft breathes on its own
    rL = np.random.default_rng(5); NL = 15
    LB_ang = rL.uniform(np.pi * 1.04, np.pi * 1.96, NL); LB_w = rL.uniform(0.025, 0.07, NL); LB_a = rL.uniform(0.5, 1.0, NL)
    LB_sw = rL.uniform(0.03, 0.10, NL) * rL.choice([-1, 1], NL); LB_p = rL.uniform(0, 1, NL); LB_b = rL.integers(1, 3, NL)
    # motes with depth of field: z 0 far .. 1 near -> size, speed (parallax), blur, brightness
    r = np.random.default_rng(31); NM = 190
    M_z = r.uniform(0, 1, NM) ** 1.3
    M_x = r.normal(SX, 560, NM); M_y = r.uniform(SY - 120, SY + 60, NM)
    M_v = (18 + 70 * M_z) * r.uniform(0.75, 1.25, NM)
    M_life = L / r.integers(2, 5, NM); M_ph = r.uniform(0, 1, NM)
    M_s = (1.0 + 4.5 * M_z ** 1.6) * r.uniform(0.8, 1.2, NM); M_sw = r.uniform(6, 28, NM) * (0.5 + M_z)
    M_swf = r.uniform(0.8, 2.2, NM)
    def fx(img, t, A, ctx):
        ph = t / L
        breath = 0.5 - 0.5 * np.cos(2 * np.pi * ph)
        lobes = np.full_like(thq, 0.18)          # each shaft: own angle, width, sway, breathing (integer cycles per loop)
        for j in range(NL):
            an = LB_ang[j] + LB_sw[j] * np.sin(2 * np.pi * (ph + LB_p[j]))
            dd = np.angle(np.exp(1j * (thq - an)))
            lobes += np.exp(-(dd / LB_w[j]) ** 2) * LB_a[j] * (0.35 + 0.65 * env((ph * LB_b[j] + LB_p[j]) % 1.0))
        srcL = (np.exp(-(rq / (190 / q)) ** 2) * 1.0 + np.exp(-(rq / (520 / q)) ** 2) * 0.55) * (0.85 + 0.25 * breath)
        Aq = np.zeros((hq, wq), np.float32); Aq[CY // q:] = cv2.resize(A, (wq, CH // q), interpolation=cv2.INTER_AREA)
        occl = srcL * lobes * np.clip(1 - Aq * 1.15, 0, 1) ** 1.5           # only light that gets past the cloud
        shafts = radial_scatter(occl, sxq, syq)
        rays = np.clip(shafts * 1.8 - occl * 0.4, 0, None)
        ctx['rays'] = up(cv2.GaussianBlur(rays, (0, 0), 1.2))
        core = np.clip((210 - rr) / 40, 0, 1) * (0.50 + 0.10 * breath) + np.exp(-(rr / 200) ** 2) * (0.18 + 0.08 * breath)
        img += core[..., None] * np.array([0.95, 0.90, 1.0])
        img += (np.exp(-(rr / 260) ** 2) * (0.30 + 0.12 * breath) + np.exp(-(rr / 700) ** 2) * (0.22 + 0.10 * breath))[..., None] * np.array([0.85, 0.70, 1.0])
        img += band[..., None] * np.array([0.30, 0.24, 0.45]) * (0.8 + 0.4 * breath)
        # motes in 3 focus buckets (DOF): far small sharp-ish, mid, near big soft bokeh
        bk = [np.zeros((H, W), np.float32) for _ in range(3)]
        for j in range(NM):
            age = ((t / M_life[j] + M_ph[j]) % 1.0)
            y = M_y[j] - M_v[j] * age * M_life[j]; x = M_x[j] + M_sw[j] * np.sin(2 * np.pi * (age * M_swf[j]) + j)
            lit = np.exp(-(((x - SX) / 850) ** 2 + ((y - SY) / 480) ** 2))
            a = env(age) * lit * (0.95 - 0.45 * M_z[j])
            if a < 0.01: continue
            b = 0 if M_z[j] < 0.4 else (1 if M_z[j] < 0.75 else 2)
            cv2.circle(bk[b], (int(x * 4), int(y * 4)), max(3, int(M_s[j] * 4)), float(a), -1, cv2.LINE_AA, shift=2)
        mo = cv2.GaussianBlur(bk[0], (0, 0), 0.8) + blur(bk[0], 7) * 0.5 + cv2.GaussianBlur(bk[1], (0, 0), 2.2) + blur(bk[1], 9) * 0.4 + blur(bk[2], 7) * 1.1
        ctx['motes'] = mo
        ctx['L'] = 0.55 + 0.25 * breath
        return breath
    def star_layer(img, t):
        st = np.zeros_like(img); T.frame(st, t); img += st * starmask[..., None] * 0.6
    def finish(img, ctx, a, gx, gy, dz):
        img[CY:] += silver(a, gx, gy, dz, SX, SY - CY, ctx['L'], prox)[..., None] * np.array([1.0, 0.93, 1.0], np.float32)
        ra = ctx['rays'].copy(); ra[CY:] *= (1 - 0.8 * a)                                      # shafts live in the air above/between cloud tops
        ra *= np.clip((rr - 180) / 160, 0, 1)                                                  # keep the sun disc readable
        img += ra[..., None] * np.array([0.60, 0.53, 0.92], np.float32) * 0.55
        img += ctx['motes'][..., None] * np.array([0.95, 0.90, 1.0], np.float32)

# ---------------- RUN ----------------
if MODE == 'run':
    VP = np.array([W / 2, H * 0.64])
    Z = S.Stream(L); _r = np.random.default_rng(7); Z.sz = _r.uniform(2.4, 4.6, len(Z.t0)); Z.br = _r.uniform(0.75, 1.0, len(Z.t0))
    base_glow = np.exp(-(((xx - W / 2) / 900) ** 2 + ((yy - H * 0.68) / 170) ** 2))[..., None] * np.array([0.20, 0.15, 0.36], np.float32)
    def bez(p0, p1, p2, p3, u):
        u = np.asarray(u)[..., None]
        return (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3 * p3
    RUN = [((180, 100), (650, 260), (1100, 520), 0.0, 4.2, 1.00, 1.00),
           ((2560, 60), (2150, 200), (1600, 470), 3.0, 3.6, 0.80, 0.85),
           ((-60, 420), (500, 380), (1000, 560), 6.0, 3.2, 0.65, 0.75),
           ((2700, 380), (2200, 330), (1650, 560), 8.6, 3.0, 0.60, 0.70),
           ((900, -40), (1050, 200), (1250, 450), 10.4, 2.8, 0.55, 0.65)]
    RUN = [(np.array(a, float), np.array(b, float), np.array(c, float), t0, d, s, br) for a, b, c, t0, d, s, br in RUN]
    rr = np.sqrt((xx - VP[0]) ** 2 + ((yy - VP[1]) / 0.5) ** 2)
    prox = np.exp(-(((xx - VP[0]) / 760) ** 2 + ((yy - VP[1]) / 320) ** 2))[CY:]
    behind = np.clip(1 - np.sqrt((xx - VP[0]) ** 2 + ((yy - VP[1]) / 0.6) ** 2) / 420, 0, 1) ** 0.8   # runners dive into the cloud near the VP
    rd_ = np.random.default_rng(41); DUST = []
    for j in range(len(RUN)):
        n = 700
        DUST.append(dict(u=np.sort(rd_.uniform(0.0, 0.92, n)), life=rd_.uniform(0.8, 1.8, n), sz=rd_.uniform(1.4, 4.0, n),
                         off=rd_.normal(0, 1, (n, 2)), drop=rd_.uniform(10, 45, n), k=rd_.uniform(0.3, 1.0, n),
                         zj=rd_.uniform(-0.25, 0.25, n)))
    UI = np.linspace(0, 1, 200)
    SPR = {}
    def ease(x): return 1 - (1 - x) ** 1.6
    def fx(img, t, A, ctx):
        core = np.zeros((H, W), np.float32); dk = [np.zeros((H, W), np.float32) for _ in range(3)]; flash = 0.0; HEADS = []
        for j, (p0, p1, p2, t0, d, s, br) in enumerate(RUN):
            for dt in ((t - t0) % L, (t - t0) % L + L):
                if dt > d + 2.0: continue
                tau = dt / d
                if tau <= 1.0:
                    u = ease(tau); us = np.linspace(max(0, ease(max(0, tau - 0.55))), u, 80)
                    P = bez(p0, p1, p2, VP, us); sc = s * (1 - 0.6 * us)
                    fade = np.clip((1 - tau) / 0.25, 0, 1) * np.clip(tau / 0.08, 0, 1)
                    for qq in range(len(P) - 1):
                        w = max(1, int(round(2 + 40 * sc[qq] * (qq / len(P)) ** 1.5)))
                        cv2.line(core, tuple((P[qq] * 4).astype(int)), tuple((P[qq + 1] * 4).astype(int)),
                                 float(br * fade * (qq / len(P)) ** 1.6), w, cv2.LINE_AA, shift=2)
                    hx, hy = P[-1]; HEADS.append((hx, hy, sc[-1], br * fade))
                    cv2.circle(core, (int(hx * 4), int(hy * 4)), int(max(4, 24 * sc[-1]) * 4), float(1.8 * br * fade), -1, cv2.LINE_AA, shift=2)
                fa = dt - d + 0.45
                if 0 <= fa <= 2.4:
                    rise = np.sin(np.pi / 2 * min(fa / 0.6, 1)) ** 2
                    fall = 1 if fa < 0.6 else 0.5 + 0.5 * np.cos(np.pi * (fa - 0.6) / 1.8)
                    flash += br * rise * fall * 0.8
                D = DUST[j]
                born = d * np.interp(D['u'], ease(UI), UI)
                age = (dt - born) / D['life']; alive = (age >= 0) & (age <= 1)
                if alive.any():
                    P = bez(p0, p1, p2, VP, D['u'][alive]); sc = s * (1 - 0.6 * D['u'][alive])
                    a_ = age[alive]
                    P = P + D['off'][alive] * (6 + 30 * a_)[:, None] * sc[:, None]
                    P[:, 1] += D['drop'][alive] * a_ ** 1.5
                    al = D['k'][alive] * br * (1 - a_) ** 1.3 * np.clip(a_ / 0.05, 0, 1) * 0.9
                    zz = np.clip(sc + D['zj'][alive], 0, 1.2)       # dust depth around its runner -> focus bucket
                    for (x, y), a, z, sz in zip(P, al, zz, D['sz'][alive]):
                        b = 0 if z < 0.5 else (1 if z < 0.85 else 2)
                        cv2.circle(dk[b], (int(x * 4), int(y * 4)), int(max(0.8, sz * (0.4 + 0.8 * z)) * 4), float(a * (1.0 - 0.3 * (b == 2))), -1, cv2.LINE_AA, shift=2)
        g = cv2.GaussianBlur(core, (0, 0), 2.5) + blur(core, 14) * 0.7 + blur(core, 50) * 0.4
        g += cv2.GaussianBlur(dk[0], (0, 0), 0.9) + blur(dk[0], 7) * 0.5 + cv2.GaussianBlur(dk[1], (0, 0), 2.0) + blur(dk[1], 8) * 0.45 + blur(dk[2], 6) * 1.0
        hl = np.zeros_like(img)
        for hx, hy, z, a in HEADS:
            k = int(260 * z) | 1
            if k not in SPR: SPR[k] = S.cross(k)
            S.add(hl, SPR[k], hx, hy, 0.9 * a, (1, 0.97, 1))
        ctx['run'] = g[..., None] * LAV + hl
        ctx['flash'] = flash
        # light from the arrival point glowing INSIDE the cloud (transmits through thin parts)
        ctx['inner'] = (np.exp(-(rr / 260) ** 2) * 0.9 + np.exp(-(rr / 700) ** 2) * 0.35) * flash
        return flash
    def star_layer(img, t):
        T.frame(img, t); Z.frame(img, t)
    def finish(img, ctx, a, gx, gy, dz):
        lay = ctx['run']; f = ctx['flash']
        front = lay * (1 - behind[..., None]); back = lay * behind[..., None]
        back[CY:] *= (1 - a[..., None] * 0.92)                      # part that has gone into the cloud is hidden by it
        img += front + back
        inner = ctx['inner'].copy()                                   # glow in the air + seen through thin/far cloud
        inner[CY:] *= np.clip(1 - a, 0, 1) * 0.55 + a * 0.30 * (1 - dz)
        img += (inner * 0.55)[..., None] * np.array([0.85, 0.75, 1.0], np.float32)
        img += (np.exp(-(rr / 90) ** 2) * 0.6 * f * (1 - np.pad(a, ((CY, 0), (0, 0))) * 0.7))[..., None] * np.array([0.85, 0.75, 1.0], np.float32)
        img[CY:] += silver(a, gx, gy, dz, VP[0], VP[1] - CY, 0.2 + 0.9 * min(f, 1.2), prox)[..., None] * np.array([1.0, 0.93, 0.98], np.float32)

def look(img):
    """finishing grade for a dark venue: soft bloom, gentle toe, lavender highlight shoulder (no white clip), black stays black"""
    Y = img @ YW
    bl = blur(np.clip(Y - 0.35, 0, None), 40)
    img = img + bl[..., None] * np.array([0.55, 0.45, 0.95], np.float32) * 0.12
    img = np.clip(img, 0, None)
    img = img ** 1.04                                                   # slight toe: deeper blacks between clouds
    hi = np.clip(img - 0.78, 0, None)
    img = np.minimum(img, 0.78) + 0.16 * np.tanh(hi / 0.16) * np.array([0.92, 0.88, 1.0], np.float32)
    return img

args = [FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-']
if OUT.endswith('.mov'): args += ['-c:v', 'prores_ks', '-profile:v', '3', '-pix_fmt', 'yuv422p10le', OUT]
else: args += ['-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-pix_fmt', 'yuv420p', OUT]
enc = subprocess.Popen(args, stdin=subprocess.PIPE)
if PNG: os.makedirs(PNG, exist_ok=True)
t0w = time.time()
for i in range(F0, F0 + NF):
    src = rc(); dep = rdp() if rdp else None
    col, a, haze, dz, gx, gy = grade(src, dep)
    t = i / FPS
    img = base_glow.copy(); star_layer(img, t)
    ctx = {}
    fx(img, t, a, ctx)
    img = np.clip(img, 0, 1.2)
    img[CY:] += haze
    bg = cv2.GaussianBlur(img[CY:], (0, 0), 5)
    img[CY:] = img[CY:] * (1 - a[..., None]) + col * a[..., None]
    # forward scatter: thin cloud in front of bright air lights up instead of reading as a dark outline
    img[CY:] += bg * (4 * a * (1 - a) * (0.6 + 0.4 * (1 - dz)))[..., None] * 0.85
    finish(img, ctx, a, gx, gy, dz)
    img = look(img)
    out = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    enc.stdin.write(out.tobytes())
    if PNG: cv2.imwrite(os.path.join(PNG, f'{i:04d}.png'), out[..., ::-1])
    if i % 60 == 0: print(i, round(time.time() - t0w, 1), flush=True)
enc.stdin.close(); enc.wait()

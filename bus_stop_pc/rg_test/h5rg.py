"""H5 lens-bokeh + per-piece glow test (instead of Trapcode Particular / Universe Glow).
Base + motion = v23 frame() (v22 pressed-down plate, bridge light wave, river reflections half a beat later,
no glass sweep / moving darkening / beat strobe / snow / bus).  v22 random lens bokeh is replaced by:
  * lens bokeh born at the H5 light pieces, taking each piece's colour, 3 depth layers
    (near = big + soft + faint, mid, far = small + crisp), 7-blade aperture, bright rim, slight colour fringe,
    cat-eye toward the frame edges, slow ballad drift (v22 bokeh speed x1.5), loop-exact lifetimes
  * glow per light piece proportional to its brightness every frame (so the bridge wave and the
    river reflections bloom more when they brighten)
usage: h5rg.py still F | render F0 N out.mkv"""
import sys, os, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
V23 = os.path.join(os.path.dirname(HERE), "v23")
MODE = sys.argv[1]; ARGS = sys.argv[2:]
sys.argv = ["h5v23.py", "still", "0.5"]
sys.path.insert(0, V23)
import types, re
_src = open(os.path.join(V23, "h5v23.py"), encoding="utf8").read()
WAVE_GAIN = float(os.environ.get("WAVE_GAIN", "2.4")); REFL_GAIN = float(os.environ.get("REFL_GAIN", "1.7"))
assert "gn * (1 + 1.6 * np.exp" in _src and "wv = 1 + 1.1 * np.exp" in _src
_src = _src.replace("gn * (1 + 1.6 * np.exp", f"gn * (1 + {WAVE_GAIN} * np.exp").replace("wv = 1 + 1.1 * np.exp", f"wv = 1 + {REFL_GAIN} * np.exp")
B = types.ModuleType("h5v23"); B.__file__ = os.path.join(V23, "h5v23.py"); exec(compile(_src, B.__file__, "exec"), B.__dict__)
# v23 scene at 1320x480 (file untouched); bigger bridge wave + reflections for distance viewing
from common import T, FPS, imwrite, centroids

H, W = B.H, B.W
rng = np.random.default_rng(77)

# ------------------------------------------------------------------ light mask for the glow
allp = np.zeros((H, W), np.float32)
for k, L in B.PC.items(): allp = np.maximum(allp, (L > 0).astype(np.float32))
refl = (B.COLD > 0).astype(np.uint8)
refl = cv2.dilate(refl, np.ones((3, 9), np.uint8)).astype(np.float32)          # reflections wander sideways
lamp = np.zeros((H, W), np.float32)
for nm in ["street_lamp_head", "ad_lightbox"]:
    lamp = np.maximum(lamp, (B.E[nm] > 0.5).astype(np.float32))
LM = np.maximum.reduce([cv2.dilate(allp, np.ones((3, 3), np.uint8)), refl, lamp])
LM = cv2.GaussianBlur(LM, (0, 0), 0.8)[..., None]
ADBOX = cv2.GaussianBlur((B.E["ad_lightbox"] > 0.5).astype(np.float32), (0, 0), 1.0)[..., None]


def glow(o):
    """Universe-Glow style: emissive part of each light, weighted so brighter pieces bloom more, 4 radii, screen."""
    hp = np.clip(o - cv2.GaussianBlur(o, (0, 0), 2.5) * 0.6, 0, 1) * LM
    hp = hp * (1 - 0.75 * ADBOX) + o * ADBOX * 0.10         # big lightbox: soft spill only, not a white blob
    lum = hp.max(2, keepdims=True)
    e = hp * np.clip(lum / 0.35, 0, 2.2) ** 0.7               # intensity-proportional
    g = (0.55 * cv2.GaussianBlur(e, (0, 0), 1.2) + 0.55 * cv2.GaussianBlur(e, (0, 0), 4.0)
         + 0.45 * cv2.GaussianBlur(e, (0, 0), 11.0) + 0.30 * cv2.GaussianBlur(e, (0, 0), 30.0))
    m = g.mean(2, keepdims=True); g = np.clip(m + (g - m) * 1.25, 0, None)   # keep the light's own colour, a touch richer
    g = np.clip(g, 0, 1)
    return 1 - (1 - o) * (1 - g)


# ------------------------------------------------------------------ lens bokeh from the light pieces
SRC = []          # (x, y, colour, weight, depth-of-source)
PG = B.PG
for g, lab in B.PC.items():
    if g in ("stars_sky",): continue
    n = int(lab.max())
    if n == 0: continue
    cx, cy = centroids(lab)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(np.float32)
    for i in range(1, n + 1):
        if area[i] < 1: continue
        x, y = cx[i], cy[i]
        xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        c = B.P[max(yi - 1, 0):yi + 2, max(xi - 1, 0):xi + 2].reshape(-1, 3).max(0)
        lumv = float(c.max())
        if lumv < 0.35: continue
        SRC.append((x, y, c / max(c.max(), 1e-3), lumv * np.sqrt(area[i]), g))
for nm in ["street_lamp_head"]:
    ys_, xs_ = np.nonzero(B.E[nm] > 0.5); x, y = xs_.mean(), ys_.mean()
    c = B.P[int(y), int(x)]; SRC.append((x, y, c / c.max(), 6.0, nm))
SW = np.array([s[3] for s in SRC]); SW = SW / SW.sum()
print("bokeh sources", len(SRC), flush=True)

BLADES = 7; ROT = 0.31


def aperture(R, soft, rng):
    """one aperture image (S x S x 3): 7 rounded blades, brighter rim, faint inner texture, R/B fringe."""
    S = int(2 * (R * 1.06 + soft * 3 + 3)) | 1
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) - S // 2
    ang = np.arctan2(yy, xx) - ROT; r = np.hypot(xx, yy)
    seg = 2 * np.pi / BLADES
    a = (ang % seg) - seg / 2
    poly = np.cos(seg / 2) / np.cos(a)                       # polygon radius factor (1 at corners)
    shape = 0.72 * poly + 0.28                               # rounded blades: mostly round, visibly polygonal
    out = np.zeros((S, S, 3), np.float32)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), max(R * 0.12, 1.0))
    tex = 1 + 0.06 * tex / (tex.std() + 1e-6)
    for ch, k in zip(range(3), (0.985, 1.0, 1.018)):         # BGR: blue a bit smaller, red a bit larger -> fringe
        Rk = R * k * shape
        edge = np.clip((Rk - r) / max(soft, 0.6) + 0.5, 0, 1)
        rim = 1 + 0.35 * np.exp(-((Rk - r) / max(R * 0.09, 1.0)) ** 2)
        out[..., ch] = edge * rim * tex
    return out


LAYERS = {  # n, radius range (px @1320), edge softness, extra blur, opacity range, speed (px/s), lifetimes per loop
    "far":  dict(n=70, R=(4.5, 9.0),  soft=0.8, blur=0.0, op=(0.45, 0.80), sp=(1.5, 3.5), k=(4, 8)),
    "mid":  dict(n=22, R=(14., 26.), soft=1.2, blur=0.6, op=(0.14, 0.26), sp=(3.0, 6.0), k=(3, 5)),
    "near": dict(n=10, R=(42., 80.), soft=2.5, blur=2.5, op=(0.06, 0.10), sp=(5.0, 9.0), k=(2, 3)),
}
BOK = []
for lay, cfg in LAYERS.items():
    for j in range(cfg["n"]):
        R = float(rng.uniform(*cfg["R"]))
        spr = aperture(R, cfg["soft"] * R / 10 if lay != "far" else cfg["soft"], rng)
        if cfg["blur"] > 0: spr = cv2.GaussianBlur(spr, (0, 0), cfg["blur"] * R / 10)
        k = int(rng.integers(cfg["k"][0], cfg["k"][1] + 1))
        lives = []
        for _ in range(k):
            s = SRC[int(rng.choice(len(SRC), p=SW))]
            sp = float(rng.uniform(*cfg["sp"])) * 1.5 / 1.5                     # speeds already chosen as v22 x1.5
            th = rng.uniform(-np.pi * 0.85, -np.pi * 0.15)                       # mostly rising, drifting sideways
            col = s[2]; cm = col.mean(); col = np.clip(cm + (col - cm) * 1.9, 0.05, None); col = col / col.max() * rng.uniform(0.9, 1.05)
            jit = (rng.normal(0, 3), rng.normal(0, 3)) if lay == "far" else (rng.normal(0, R * 0.3), rng.normal(0, R * 0.3))
            lives.append((s[0] + jit[0], s[1] + jit[1], sp * np.cos(th), sp * np.sin(th), col, min(1.0, s[3] / np.percentile(SW * SW.size * 1.0, 70) if False else 1.0)))
        BOK.append(dict(lay=lay, R=R, spr=spr, op=float(rng.uniform(*cfg["op"])), k=k, lives=lives, ph=float(rng.uniform(0, 1))))


def bokeh(o, t):
    add = np.zeros_like(o)
    cx, cy = W / 2, H / 2
    for b in BOK:
        L = T / b["k"]; u = t / L + b["ph"]; j = int(np.floor(u)) % b["k"]; f = u - np.floor(u)
        x0, y0, vx, vy, col, _ = b["lives"][j]
        env = np.sin(np.pi * f) ** 2                                             # fades in at the light, fades out
        x = x0 + vx * (f - 0.15) * L; y = y0 + vy * (f - 0.15) * L                # born just before the source, drifts past it
        spr = b["spr"]; S = spr.shape[0]
        xf, yf = x - S / 2, y - S / 2; xi, yi = int(np.floor(xf)), int(np.floor(yf))
        spr = cv2.warpAffine(spr, np.float32([[1, 0, xf - xi], [0, 1, yf - yi]]), (S, S), flags=cv2.INTER_LINEAR)
        ex, ey = (x - cx) / cx, (y - cy) / cy; d = np.hypot(ex, ey)
        if d > 0.35 and b["lay"] != "far":                                      # cat-eye toward the frame edges
            g = np.mgrid[0:S, 0:S].astype(np.float32); R2 = b["R"] * 1.15; off = b["R"] * 0.55 * (d - 0.35)
            m = np.clip((R2 - np.hypot(g[1] - S / 2 + ex / d * off, g[0] - S / 2 + ey / d * off)) / 2.0, 0, 1)
            spr = spr * m[..., None]
        xa, ya = max(xi, 0), max(yi, 0); xb, yb = min(xi + S, W), min(yi + S, H)
        if xa >= xb or ya >= yb: continue
        add[ya:yb, xa:xb] += spr[ya - yi:yb - yi, xa - xi:xb - xi] * col * b["op"] * env
    add = np.clip(add, 0, 1)
    return 1 - (1 - o) * (1 - add)


def final(i):
    t = i / FPS
    o = B.frame(t)
    o = glow(o)
    o = bokeh(o, t)
    return np.clip(o, 0, 1)


if __name__ == "__main__":
    OUT = r"E:\밤무대_버스정류장_PC\rg_test"
    if MODE == "still":
        for f in ARGS:
            i = int(f)
            imwrite(os.path.join(OUT, f"H5rg_still_{i:04d}.png"), (final(i) * 255 + 0.5).astype(np.uint8))
            imwrite(os.path.join(OUT, f"H5rg_noglow_{i:04d}.png"), (np.clip(B.frame(i / FPS), 0, 1) * 255 + 0.5).astype(np.uint8))
        print("stills done")
    else:
        import subprocess, time
        F0, N, path = int(ARGS[0]), int(ARGS[1]), ARGS[2]
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                              "-c:v", "ffv1", "-pix_fmt", "bgr0", path], stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(F0, F0 + N):
            p.stdin.write((final(i) * 255 + 0.5).astype(np.uint8).tobytes())
            if (i - F0) % 60 == 0: print(i - F0, N, round(time.time() - t0), "s", flush=True)
        p.stdin.close(); p.wait(); print("done", path, round(time.time() - t0), "s")

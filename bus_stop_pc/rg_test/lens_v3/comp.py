"""H5 composite: sharp foreground (bus stop, poles, lamp, cafe, fence and ground) over the Blender lens render,
then a physically shaped glow (several radii summed ~ 1/r falloff, Deep-Glow style) on the scene-linear frame,
so each light piece blooms in proportion to how bright it is in that frame (bridge wave, reflection echo,
bokeh discs included), then display transform with a soft highlight shoulder.
usage: comp.py FGDIR LENSDIR OUTDIR K0 N   (writes c_####.png 1320x480)"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from view import disp, disp_cp
HERE = os.path.dirname(os.path.abspath(__file__))
RW, RH = 1320, 480
FGA = cv2.resize(np.load(os.path.join(HERE, "fg_alpha_plate.npy")), (RW, RH), interpolation=cv2.INTER_AREA)[..., None]
GLOW = [(1.5, 0.45), (5.0, 0.30), (14.0, 0.18), (40.0, 0.10), (110.0, 0.05)]
G_THR, G_AMT = 0.55, float(os.environ.get("G_AMT", "0.55"))


def rd(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)[..., :3]


def glow(lin):
    lum = lin.max(2, keepdims=True)
    e = lin * np.clip((lum - G_THR) / lum.clip(1e-4), 0, 1)        # only the part above the threshold, light's own colour
    g = sum(w * cv2.GaussianBlur(e, (0, 0), s) for s, w in GLOW)
    return lin + G_AMT * g


NEAR = os.environ.get("NEARDIR", ""); NEAR_GAIN = float(os.environ.get("NEAR_GAIN", "1.0"))   # v3: near lens bokeh


def near(k):   # v3 near floating bokeh (bk_near.py): R, G, B each from its own focus render -> lens colour fringe
    if not NEAR: return 0
    return np.dstack([rd(os.path.join(NEAR, f"{c}_{k + 1:04d}.hdr"))[..., i] for i, c in ((0, "B"), (1, "G"), (2, "R"))])


def comp(fg_p, lens_p, k=None):
    fg = cv2.resize(rd(fg_p), (RW, RH), interpolation=cv2.INTER_AREA)
    bg = rd(lens_p)
    lin = fg * FGA + bg * (1 - FGA)
    out = glow(lin)
    if k is not None and NEAR: out = out + NEAR_GAIN * near(k)   # in front of everything, light only adds
    return out


if __name__ == "__main__":
    FG, LE, OUT, K0, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    os.makedirs(OUT, exist_ok=True)
    for k in range(K0, K0 + N):
        o = disp_cp(comp(os.path.join(FG, f"f_{k:04d}.hdr"), os.path.join(LE, f"r_{k + 1:04d}.hdr"), k))
        cv2.imencode(".png", o)[1].tofile(os.path.join(OUT, f"c_{k:04d}.png"))
        if k % 40 == 0: print(k, flush=True)

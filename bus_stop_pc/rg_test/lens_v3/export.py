"""H5 bokeh test - scene layers for the Blender lens.
Scene = h5tc.frame(t): v22 H5 (pressed-down plate, slow per-light breathing, water columns) without the rejected
glass sweeps / lightbox stutter / snow / bus / beat strobe / moving darkening, plus the big bridge light wave
(left->right, per piece) and the river reflection columns following half a beat later.
Per frame (loop 17.5-25.5 s = frames 525..764 @30) writes, at plate res 1808x656, scene-linear HDR:
  bg/b_####.hdr   background (sky, skyline, bridge, river, view through the shelter glass); foreground holes
                  filled by push-pull so the lens never pulls a pole's colour into the blur
  fg/f_####.hdr   the same HDR frame (the in-focus foreground is cut from it with fg_alpha_plate.npy)
  v22/v_####.png  untouched v22 frame (its own random bokeh) at 1320x480 for the comparison
HDR: display -> linear (2.2), then highlights are lifted back over 1.0 (the 8-bit plate clipped them), more where a
piece is lifted by the bridge wave or a reflection column by its half-beat echo, so bokeh discs and glow stay bright.
usage: export.py OUT F0 N [still]"""
import os, sys
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import numpy as np, cv2, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT, F0, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); STILL = len(sys.argv) > 4 and sys.argv[4] == "still"
FGONLY = os.environ.get("FGONLY") == "1"   # re-write fg/ only (matte fix; bg and the lens render are unchanged)
KOFF = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "still" else 0   # file index of the first frame (chunks)
TC = os.path.join(os.path.dirname(HERE), "h5tc")
sys.argv = ["h5tc.py", "lib"]; sys.path.insert(0, TC)
import h5tc as S                     # (chdirs into h5tc)
if os.environ.get("NOFLOW") == "1":   # 재현 12/9 12:30 "옆으로 흐르는 빛은 빼자": no bridge light wave, no half-beat
    S.WAVE_GAIN = 0.0; S.REFL_GAIN = 0.0  # reflection echo, no tiny headlights crossing the bridge
    S.M.cars = []
from fx2 import lens_bokeh_apply
M = S.M
FG = np.load(os.path.join(HERE, "fg_alpha_plate.npy"))
OBJ = np.load(os.path.join(HERE, "obj_alpha_plate.npy"))   # holes = objects only; ground below the rail keeps its own pixels
HOLE = cv2.dilate((OBJ > 0.02).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)


def pushpull(img, hole):
    w = 1 - hole
    pyr = [(img * w[..., None], w)]
    while min(pyr[-1][1].shape) > 4:
        a, b = pyr[-1]
        pyr.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    a, b = pyr[-1]; cur = a / np.maximum(b, 1e-6)[..., None]
    for a, b in reversed(pyr[:-1]):
        up = cv2.resize(cur, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        val = a / np.maximum(b, 1e-6)[..., None]; k = np.clip(b * 4, 0, 1)[..., None]
        cur = val * k + up * (1 - k)
    return img * w[..., None] + cur * hole[..., None]


def smooth(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)


PIECE = S.PIECE; COLD = M.COLD
ADB = np.zeros((S.H, S.W), np.float32); ADB[296:508, 264:396] = 1; ADB = cv2.GaussianBlur(ADB, (0, 0), 2)   # ad lightbox: printed poster, keep it readable (no HDR lift)
# HDR lift only for real light sources: everything behind the focus (city, bridge, river) + the lamps and cafe
# windows in the foreground. Lit surfaces (bench, pavement, shelter frame) stay as they are.
EMF = np.zeros((S.H, S.W), np.float32)
cv2.circle(EMF, (1640, 72), 18, 1, -1)
for x in (442, 575, 660): cv2.circle(EMF, (x, 242), 8, 1, -1)
EMF[250:460, 1660:] = np.load(os.path.join(HERE, "fg_sam.npz"))["cafe"][250:460, 1660:].astype(np.float32) > 0.5
LIFT = np.clip((1 - FG) + EMF, 0, 1); LIFT = cv2.GaussianBlur(LIFT, (0, 0), 1.0) * (1 - ADB)
EXRH = []


def wr(p, a, prm=()):
    ok, buf = cv2.imencode(os.path.splitext(p)[1], a, list(prm)); assert ok, p; buf.tofile(p)


def hdr(o, G, wv):
    lin = np.power(np.clip(o, 0, 1), 2.2)
    lum = o.max(2)
    hl = smooth(lum, 0.45, 0.97)
    wavek = (G[PIECE] - 1).astype(np.float32) * (PIECE > 0)
    refk = np.where(COLD > 0, wv[COLD] - 1, 0).astype(np.float32)
    k = 1 + (5.0 * hl ** 2 + (2.0 * wavek + 2.5 * refk) * hl) * LIFT
    return (lin * k[..., None]).astype(np.float32)


if __name__ == "__main__":
    for d in ("bg", "fg", "v22"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
    t0 = time.time()
    for kk in range(KOFF, KOFF + N):
        i = F0 + kk; t = i / S.FPS
        o, G, wv = S.frame(t)
        h = hdr(o, G, wv)
        if not FGONLY:
          b = pushpull(h, HOLE)
          wr(os.path.join(OUT, "bg", f"b_{kk:04d}.hdr"), b.astype(np.float32), EXRH)
        wr(os.path.join(OUT, "fg", f"f_{kk:04d}.hdr"), h, EXRH)
        if not STILL and not FGONLY:
            v = lens_bokeh_apply(M.out(M.frame(t)), M.BOK, t, int(round(t * 30)))
            wr(os.path.join(OUT, "v22", f"v_{kk:04d}.png"), (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8))
        if kk % 20 == 0: print(kk, N, round(time.time() - t0), "s", flush=True)
    print("done", round(time.time() - t0), "s")

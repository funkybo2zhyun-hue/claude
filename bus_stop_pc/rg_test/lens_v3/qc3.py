"""v3 QC over all 240 frames (and the 239->0 loop seam):
 - frame-to-frame mean abs change of comp + near-bokeh layer alone, spikes vs local median
 - highlight saturation: share of pixels with a channel >= 250, and fully white (all >= 250)
usage: qc3.py RUNDIR"""
import sys, os, numpy as np, cv2
R = sys.argv[1]; N = 240
rd8 = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1).astype(np.float32)
rdh = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)[..., :3]
C = [rd8(f"{R}/comp/c_{i:04d}.png") for i in range(N)]
d = np.array([np.abs(C[(i + 1) % N] - C[i]).mean() for i in range(N)])
med = np.median(d)
print("comp diff: median %.3f max %.3f at %d->%d, seam 239->0 %.3f" % (med, d.max(), d.argmax(), (d.argmax() + 1) % N, d[N - 1]))
print("comp spikes >2x median:", [(i, round(float(d[i]), 3)) for i in range(N) if d[i] > 2 * med])
nd = []
prev = None
for i in list(range(N)) + [0]:
    x = sum(rdh(f"{R}/near/{c}_{i + 1:04d}.hdr") for c in "RGB")
    if prev is not None: nd.append(np.abs(x - prev).mean())
    prev = x
nd = np.array(nd); nm = np.median(nd)
print("near diff: median %.4f max %.4f at %d, seam 239->0 %.4f (ratio %.2f)" % (nm, nd.max(), nd.argmax(), nd[-1], nd[-1] / nm))
print("near spikes >2x median:", [(i, round(float(nd[i]), 4)) for i in range(N) if nd[i] > 2 * nm])
sat = np.array([(c.max(2) >= 250).mean() for c in C]) * 100
wht = np.array([(c.min(2) >= 250).mean() for c in C]) * 100
print("saturated %% (any ch>=250): mean %.3f max %.3f ; white %%: mean %.4f max %.4f" % (sat.mean(), sat.max(), wht.mean(), wht.max()))

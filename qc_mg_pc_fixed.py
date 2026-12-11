# QC of the AE output: every-frame adjacent diff (660x240 + centre crop full res), seam, clipping; contact sheet
import sys, subprocess, numpy as np, cv2, json
src, outdir = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src); fr = []; crops = []
while True:
    ok, f = cap.read()
    if not ok: break
    fr.append(cv2.resize(f, (660, 240), interpolation=cv2.INTER_AREA).astype(np.float32))
    h, w = f.shape[:2]; crops.append(f[h//2-200:h//2+200, w//2-400:w//2+400].astype(np.float32))
    if len(fr) == 1: clip = []
    clip.append(float((f.max(2) >= 250).mean()))
n = len(fr)
d = [float(np.abs(fr[i] - fr[(i + 1) % n]).mean()) for i in range(n)]
dc = [float(np.abs(crops[i] - crops[(i + 1) % n]).mean()) for i in range(n)]
med = float(np.median(d)); medc = float(np.median(dc))
rep = {'frames': n, 'adj_median': med, 'adj_max_ratio': max(d) / med, 'adj_max_at': int(np.argmax(d)),
       'seam_ratio': d[-1] / med, 'crop_max_ratio': max(dc) / medc, 'crop_seam_ratio': dc[-1] / medc,
       'clip_pct_max': 100 * max(clip), 'over2x': [i for i in range(n) if d[i] > 2 * med]}
print(json.dumps(rep, indent=1)); json.dump(rep, open(outdir + '/qc.json', 'w'), indent=1)
sheet = np.vstack([np.hstack([fr[i] for i in idx]) for idx in ([0, 60, 120], [180, 240, 300])])
cv2.imwrite(outdir + '/contact.jpg', sheet.astype(np.uint8))

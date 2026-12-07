# Pass 1: every frame of the source. Per-frame metrics -> frames.csv
import cv2, numpy as np, csv, sys
src, out = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS)
prev_g = prev_h = prev_s = None
rows = []
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    small = cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    h = cv2.normalize(h, None).flatten()
    yfull = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    r = dict(frame=i, t=round(i / fps, 4), luma_mean=float(yfull.mean()), luma_max=int(yfull.max()),
             luma_p99=float(np.percentile(yfull, 99)))
    if prev_g is not None:
        r['absdiff'] = float(cv2.absdiff(g, prev_g).mean())
        r['histdiff'] = float(cv2.compareHist(prev_h, h, cv2.HISTCMP_BHATTACHARYYA))
        flow = cv2.calcOpticalFlowFarneback(prev_g, g, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.hypot(fx, fy)
        # scale x4: flow measured at 480 px width, reported in 1920 px units
        k = 1920 / 480
        r['flow_dx_med'] = float(np.median(fx)) * k
        r['flow_dy_med'] = float(np.median(fy)) * k
        r['flow_mag_mean'] = float(mag.mean()) * k
        # edge bands (left/right 25%) where LED background usually shows beside a centred performer
        band = np.concatenate([mag[:, :120].ravel(), mag[:, 360:].ravel()])
        bx = np.concatenate([fx[:, :120].ravel(), fx[:, 360:].ravel()])
        by = np.concatenate([fy[:, :120].ravel(), fy[:, 360:].ravel()])
        r['edge_dx_med'] = float(np.median(bx)) * k
        r['edge_dy_med'] = float(np.median(by)) * k
        r['edge_mag_mean'] = float(band.mean()) * k
    rows.append(r)
    prev_g, prev_h = g, h
    i += 1
    if i % 500 == 0:
        print(i, flush=True)
keys = ['frame', 't', 'absdiff', 'histdiff', 'flow_dx_med', 'flow_dy_med', 'flow_mag_mean',
        'edge_dx_med', 'edge_dy_med', 'edge_mag_mean', 'luma_mean', 'luma_p99', 'luma_max']
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, keys, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, '')) for k in keys})
print('frames', i, 'fps', fps)

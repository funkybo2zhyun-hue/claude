# track small petal blobs in an LED box (camera removed with outside-box homography), speeds vs size
import cv2, numpy as np, subprocess, sys
vid, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); X0, Y0, X1, Y1 = [int(v) for v in sys.argv[4:8]]; LEDW = float(sys.argv[8])
W, H = 960, 540; S = 0.5
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', vid, '-vf', f"select='between(n\\,{f0}\\,{f1})',scale={W}:{H}", '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
x0, y0, x1, y1 = int(X0 * S), int(Y0 * S), int(X1 * S), int(Y1 * S)
om = np.full((H, W), 255, np.uint8); om[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = 0
prev = None; prevb = None; tracks = {}; nid = 0; act = {}
k = 0
def blobs(fr):
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] < 8) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 120)).astype(np.uint8)
    m[:y0] = 0; m[y1:] = 0; m[:, :x0] = 0; m[:, x1:] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    keep = [(cen[i][0], cen[i][1], st[i][4]) for i in range(1, n) if 4 <= st[i][4] <= 160 and max(st[i][2], st[i][3]) < 22]
    return np.array(keep).reshape(-1, 3)
while True:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3: break
    fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3); g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY); b = blobs(fr)
    if prev is not None and len(b) and len(prevb):
        pts = cv2.goodFeaturesToTrack(prev, 600, 0.01, 8, mask=om); Hm = np.eye(3)
        if pts is not None and len(pts) > 12:
            nx, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None); ok = st[:, 0] == 1
            if ok.sum() > 12:
                Hh, _ = cv2.findHomography(pts[ok], nx[ok], cv2.RANSAC, 1.5)
                if Hh is not None: Hm = Hh
        pp = cv2.perspectiveTransform(prevb[:, None, :2].astype(np.float32), Hm)[:, 0]   # where prev blobs would be if they were static content
        newact = {}
        used = set()
        for j, (bx, by, ba) in enumerate(b):
            d = np.hypot(pp[:, 0] - bx, pp[:, 1] - by); i = int(np.argmin(d))
            if d[i] < 12 and i not in used:
                used.add(i); tid = act.get(i)
                if tid is None: tid = nid; nid += 1; tracks[tid] = []
                tracks[tid].append((k, bx - pp[i, 0], by - pp[i, 1], ba)); newact[j] = tid
        act = newact
    else: act = {}
    prev = g; prevb = b; k += 1
sc = 2640.0 / LEDW * 2 * 29.97     # px/f at 960 -> px/s on a 2640-wide LED
V = []; A = []
for t in tracks.values():
    if len(t) < 8: continue
    a = np.array(t); v = np.hypot(a[:, 1].mean(), a[:, 2].mean()) * sc; V.append((v, a[:, 1].mean() * sc, a[:, 2].mean() * sc, a[:, 3].mean(), len(t)))
V = np.array(V)
print('tracks >=8 frames:', len(V))
if len(V):
    print('speed px/s @2640 p10/p50/p90', np.percentile(V[:, 0], [10, 50, 90]).round(0), ' vx med', np.median(V[:, 1]).round(0), 'vy med', np.median(V[:, 2]).round(0))
    sz = V[:, 3]; lo = V[sz <= np.median(sz)]; hi = V[sz > np.median(sz)]
    print('small petals speed med', np.median(lo[:, 0]).round(0), '| large petals', np.median(hi[:, 0]).round(0), '| petal area px@960 med', np.median(sz).round(0), '→ size on 2640 ≈', (np.sqrt(np.median(sz)) * 2640 / LEDW * 2).round(0), 'px')

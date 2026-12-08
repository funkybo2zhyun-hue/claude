# per-element LED motion with camera removed.
# python track.py video f0 f1 x0 y0 x1 y1 tag   (box in 1920x1080 px = LED content area)
# camera: homography between consecutive frames from features OUTSIDE the box (RANSAC); LED content motion = flow after warping.
import cv2, numpy as np, subprocess, sys, json
vid, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
X0, Y0, X1, Y1 = [int(v) for v in sys.argv[4:8]]; tag = sys.argv[8]
S = 0.5; W, H = 960, 540
p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', vid, '-vf', f"select='between(n\\,{f0}\\,{f1})',scale={W}:{H}", '-fps_mode', 'passthrough',
                      '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
x0, y0, x1, y1 = int(X0 * S), int(Y0 * S), int(X1 * S), int(Y1 * S)
out_mask = np.full((H, W), 255, np.uint8); out_mask[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = 0
NB = 6
rows = []; prev = None; strip = []; flows = []
k = 0
while True:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3: break
    fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3); g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    if prev is not None:
        pts = cv2.goodFeaturesToTrack(prev, 600, 0.01, 8, mask=out_mask)
        Hm = np.eye(3); ninl = 0
        if pts is not None and len(pts) > 12:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=3)
            ok = st[:, 0] == 1
            if ok.sum() > 12:
                Hm, inl = cv2.findHomography(nxt[ok], pts[ok], cv2.RANSAC, 1.5)
                if Hm is None: Hm = np.eye(3)
                else: ninl = int(inl.sum())
        gw = cv2.warpPerspective(g, Hm, (W, H), flags=cv2.INTER_LINEAR)       # next frame brought back onto prev's camera
        a = prev[y0:y1, x0:x1]; b = gw[y0:y1, x0:x1]
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 5, 1.1, 0)
        mag = np.hypot(fl[..., 0], fl[..., 1])
        # camera motion size at the box centre (what we removed)
        c = np.array([[(x0 + x1) / 2, (y0 + y1) / 2, 1.0]]).T; cm = (np.linalg.inv(Hm) @ c); cm = cm[:2, 0] / cm[2, 0] - c[:2, 0]
        bh = (y1 - y0) // NB
        band = [(float(np.median(fl[i * bh:(i + 1) * bh, :, 0])), float(np.median(fl[i * bh:(i + 1) * bh, :, 1])),
                 float(np.percentile(mag[i * bh:(i + 1) * bh], 50)), float(np.percentile(mag[i * bh:(i + 1) * bh], 90))) for i in range(NB)]
        rows.append(dict(f=f0 + k, inl=ninl, cam=[float(cm[0]), float(cm[1])], band=band, p50=float(np.percentile(mag, 50)), p90=float(np.percentile(mag, 90))))
        if k % 2 == 0 and len(flows) < 400: flows.append(fl.astype(np.float16))
    if k % 6 == 0 and len(strip) < 12: strip.append(cv2.resize(fr[y0:y1, x0:x1], None, fx=0.5, fy=0.5))
    prev = g; k += 1
json.dump(rows, open(f'E:/gugak_tmp/refmot/{tag}.json', 'w'))
np.save(f'E:/gugak_tmp/refmot/{tag}_flow.npy', np.stack(flows))
cv2.imwrite(f'E:/gugak_tmp/refmot/{tag}_strip.jpg', np.vstack([np.hstack(strip[i:i + 3]) for i in range(0, len(strip) - len(strip) % 3, 3)]))
inl = np.array([r['inl'] for r in rows]); cam = np.array([r['cam'] for r in rows])
B = np.array([r['band'] for r in rows])          # frames x bands x 4
print(tag, 'frames', len(rows), 'inliers med', int(np.median(inl)), 'camera |px/f| med (960)', np.round(np.median(np.hypot(cam[:, 0], cam[:, 1])), 2))
for i in range(NB):
    print(f'  band{i}: dx {np.median(B[:, i, 0]):+.2f} dy {np.median(B[:, i, 1]):+.2f}  |v|p50 {np.median(B[:, i, 2]):.2f} p90 {np.median(B[:, i, 3]):.2f} px/f @960')

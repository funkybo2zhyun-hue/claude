# our visibility gate on the reference LED (camera removed): % of 440x160 thumbnail px changing >=8 levels over 3 s
import cv2, numpy as np, subprocess, sys
def grab(vid, f):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', vid, '-vf', f"select='eq(n\\,{f})',scale=960:540", '-fps_mode', 'passthrough', '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(540, 960, 3)
vid = sys.argv[1]
for job in sys.argv[2:]:
    tag, f0, x0, y0, x1, y1 = job.split(':'); f0 = int(f0); x0, y0, x1, y1 = [int(int(v) / 2) for v in (x0, y0, x1, y1)]
    a = grab(vid, f0); b = grab(vid, f0 + 90)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    om = np.full(ga.shape, 255, np.uint8); om[max(0, y0 - 10):y1 + 10, max(0, x0 - 10):x1 + 10] = 0
    pts = cv2.goodFeaturesToTrack(ga, 800, 0.01, 8, mask=om); nx, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, pts, None, winSize=(31, 31), maxLevel=4); ok = st[:, 0] == 1
    Hm, inl = cv2.findHomography(nx[ok], pts[ok], cv2.RANSAC, 2.0)
    bw = cv2.warpPerspective(b, Hm, (960, 540))
    ta = cv2.resize(a[y0:y1, x0:x1], (440, 160), interpolation=cv2.INTER_AREA).astype(np.int16)
    tb = cv2.resize(bw[y0:y1, x0:x1], (440, 160), interpolation=cv2.INTER_AREA).astype(np.int16)
    d = np.abs(ta - tb).max(2)
    print(f'{tag}: {100 * (d >= 8).mean():.1f}% of thumb px change >=8 over 3 s (inliers {int(inl.sum())})')

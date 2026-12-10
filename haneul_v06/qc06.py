# every-frame QC: adjacent diff (660x240 + full-res centre crop), seam 719->0, highlight clip %, contact sheet
import subprocess, sys, os, numpy as np, cv2
f = sys.argv[1]; FF = os.environ.get('FFMPEG', 'ffmpeg')
def frames(vf, w, h):
    p = subprocess.Popen([FF, '-v', 'error', '-i', f, '-vf', vf, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, bufsize=10**8)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
A = np.stack(list(frames('scale=660:240', 660, 240))); N = len(A)
g = A.astype(np.float32).mean(3)
adj = np.array([np.abs(g[i] - g[i - 1]).mean() for i in range(1, N)] + [np.abs(g[0] - g[-1]).mean()])
m = np.median(adj)
print(f'{os.path.basename(f)} frames {N}; adj median {m:.3f} p99 {np.percentile(adj,99):.3f} max {adj.max():.3f} ({adj.max()/m:.2f}x) at {adj.argmax()+1}; seam {adj[-1]:.3f} ({adj[-1]/m:.2f}x)')
print(' top frames (index, x median):', [(int(i) + 1, round(float(adj[i] / m), 2)) for i in np.argsort(adj)[-8:]])
# full-res centre crop 1000x600 around the action
prev = None; first = None; fa = []; clip = []
for fr in frames('crop=1000:600:820:300', 1000, 600):
    x = fr.astype(np.float32).mean(2)
    if first is None: first = x
    if prev is not None: fa.append(np.abs(x - prev).mean())
    clip.append((fr.max(2) > 245).mean()); prev = x
fa.append(np.abs(first - prev).mean()); fa = np.array(fa); fm = np.median(fa)
print(f' full-res crop: adj median {fm:.3f} max {fa.max()/fm:.2f}x at {fa.argmax()+1}; seam {fa[-1]/fm:.2f}x; pixels>245: max {max(clip)*100:.2f}%')
S = np.zeros((240 * 4, 660 * 3, 3), np.uint8)
for k, i in enumerate(range(0, N, N // 12)[:12]): S[(k // 3) * 240:(k // 3 + 1) * 240, (k % 3) * 660:(k % 3 + 1) * 660] = A[i]
cv2.imwrite(f.rsplit('.', 1)[0] + '_sheet.jpg', S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])

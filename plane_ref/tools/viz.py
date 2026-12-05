# Verification sheet: every Nth frame with tracked box/axis drawn, frame index labelled.
import cv2, numpy as np, json, sys, os, glob, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def rd(f): return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
def wr(f, im, q=85): cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tofile(f)
clip = sys.argv[1]; a = int(sys.argv[2]); b = int(sys.argv[3]); step = int(sys.argv[4])
rows = json.load(open(os.path.join(ROOT, 'work', f'track_{clip}.json')))
fs = sorted(glob.glob(os.path.join(ROOT, 'frames', clip, '*.jpg')))
tiles = []
for k in range(a, min(b, len(fs) - 1) + 1, step):
    im = rd(fs[k]); r = rows[k]
    if r['x'] is not None:
        x, y = int(r['x']), int(r['y']); L = max(r['len'] or 8, 8) / 2
        if r['angle'] is not None:
            an = math.radians(r['angle'])
            cv2.line(im, (int(x - L * math.cos(an)), int(y - L * math.sin(an))), (int(x + L * math.cos(an)), int(y + L * math.sin(an))), (0, 0, 255), 2)
        cv2.circle(im, (x, y), int(L + 6), (0, 255, 255), 1)
    cv2.putText(im, str(k), (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if r['x'] is None else (0, 255, 0), 2)
    tiles.append(cv2.resize(im, (320, int(im.shape[0] * 320 / im.shape[1]))))
cols = 8
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
wr(os.path.join(ROOT, 'work', f'chk_{clip}_{a}_{b}.jpg'), sheet)
print('ok', len(tiles))

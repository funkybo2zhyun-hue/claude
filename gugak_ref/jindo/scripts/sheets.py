# Pass 3: one sequential decode; strips of 12 consecutive frames (start/mid/end) per shot,
# contact sheet (middle frame per shot), full-size PNGs for listed frames.
import cv2, csv, sys, os, numpy as np
src, outdir = sys.argv[1], sys.argv[2]
png_frames = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] else []
q = int(os.environ.get('JPGQ', '78'))
fps = 30000 / 1001
shots = list(csv.DictReader(open(f'{outdir}/cuts.csv')))
TW, TH = 480, 270

def tc(f):
    s = f / fps
    return f"{int(s // 60):02d}:{s % 60:06.3f} f{f}"

plan = {}  # shot -> list of (label, [frames])
need = set(png_frames)
for s in shots:
    a, e = int(s['start_frame']), int(s['end_frame_incl'])
    L = e - a + 1
    if L <= 36:
        groups = [('all', list(range(a, e + 1)))]
    else:
        m = a + L // 2 - 6
        groups = [('start', list(range(a, a + 12))), ('mid', list(range(m, m + 12))), ('end', list(range(e - 11, e + 1)))]
    plan[int(s['shot'])] = groups
    for _, fs in groups:
        need.update(fs)
    need.add(a + L // 2)

cap = cv2.VideoCapture(src)
tiles, full = {}, {}
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i in need:
        t = cv2.resize(f, (TW, TH), interpolation=cv2.INTER_AREA)
        tiles[i] = t
        if i in png_frames:
            full[i] = f.copy()
    i += 1

def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img

os.makedirs(f'{outdir}/strips', exist_ok=True)
for s in shots:
    k = int(s['shot'])
    rows = []
    for name, fs in plan[k]:
        cells = [label(tiles[f].copy(), tc(f)) for f in fs]
        while len(cells) % 12:
            cells.append(np.zeros((TH, TW, 3), np.uint8))
        for r in range(0, len(cells), 12):
            row = np.hstack(cells[r:r + 12])
            head = np.zeros((26, row.shape[1], 3), np.uint8)
            cv2.putText(head, f"shot {k:03d}  {name}  frames {fs[0]}-{fs[-1]} (12 consecutive)" if name != 'all' else
                        f"shot {k:03d}  all {len(fs)} frames", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
            rows.append(np.vstack([head, row]))
    cv2.imwrite(f'{outdir}/strips/shot_{k:03d}.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, q])

# contact sheet: middle frame, 8 per row, 320 px
CW, CH = 320, 180
cells = []
for s in shots:
    a, e = int(s['start_frame']), int(s['end_frame_incl'])
    mf = a + (e - a + 1) // 2
    c = cv2.resize(tiles[mf], (CW, CH), interpolation=cv2.INTER_AREA)
    c = label(c, f"#{int(s['shot'])} {float(s['start_s']):.2f}-{float(s['end_s']):.2f}s")
    cells.append(c)
while len(cells) % 8:
    cells.append(np.zeros((CH, CW, 3), np.uint8))
sheet = np.vstack([np.hstack(cells[r:r + 8]) for r in range(0, len(cells), 8)])
cv2.imwrite(f'{outdir}/contact_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

os.makedirs(f'{outdir}/full', exist_ok=True)
for f, img in full.items():
    cv2.imwrite(f'{outdir}/full/frame_{f:05d}_{f / fps:07.3f}s.png', img)
print('done', len(shots), 'decoded', i)

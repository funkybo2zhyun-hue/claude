# Paper-plane tracker.
#  - global camera pan per frame: phase correlation (translation only)
#  - plane: blob detector (local contrast [+ motion]) with gated tracking from a hand-checked seed, forward and backward,
#    or 'template' mode (multi-scale template matching, for a plane receding from camera)
#  - each clip may have several 'parts' (own seed/range/overrides), merged per frame
import cv2, numpy as np, json, sys, os, glob, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = json.load(open(os.path.join(ROOT, 'work', 'clips.json'), encoding='utf-8'))
def rd(f): return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)

def pan_shift(a, b):
    sa = cv2.resize(a, None, fx=0.5, fy=0.5); sb = cv2.resize(b, None, fx=0.5, fy=0.5)
    win = cv2.createHanningWindow(sa.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(sa, sb, win)
    return dx * 2, dy * 2, resp

def warp(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

def blob_stats(mask_pts, con_vals):
    (cx, cy), (w, h), ang = cv2.minAreaRect(mask_pts)
    if w < h: w, h = h, w; ang += 90
    ang = ((ang + 90) % 180) - 90
    return w, h, ang

def candidates(gray, ref, c, color=None):
    pol = c['polarity']
    bg = cv2.GaussianBlur(gray, (0, 0), c.get('bg_sigma', 12))
    d = gray - bg
    con = d if pol == 'bright' else (-d if pol == 'dark' else np.abs(d))
    if c.get('_med') is not None: con = np.abs(gray - c['_med'])  # fixed camera: difference from median background
    m = (con > c['contrast']).astype(np.uint8)
    if 'min_val' in c: m &= (gray > c['min_val']).astype(np.uint8)
    if c.get('white') and color is not None:
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV); m &= ((hsv[..., 1] < c['white'][0]) & (hsv[..., 2] > c['white'][1])).astype(np.uint8)
    if c.get('use_motion') and ref is not None:
        mot = (np.abs(gray - ref) > c['motion']).astype(np.uint8)
        m &= cv2.dilate(mot, np.ones((7, 7), np.uint8))
    for x0, y0, x1, y1 in c.get('mask_rects', []): m[y0:y1, x0:x1] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((c.get('close', 3),) * 2, np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a < c['min_area'] or a > c['max_area']: continue
        ys, xs = np.where(lab == i)
        w, h, ang = blob_stats(np.stack([xs, ys], 1).astype(np.float32), None)
        out.append(dict(x=float(cen[i][0]), y=float(cen[i][1]), area=a, len=float(w), wid=float(h), ang=float(ang),
                        score=float(con[lab == i].mean()) * math.sqrt(a)))
    return out

def track_blob(order, grays, pans, c, seed, colors=None):
    res = {}; pos = None; vel = (0.0, 0.0); lost = 0; last_area = None
    fwd = len(order) < 2 or order[1] > order[0]
    for j, k in enumerate(order):
        if j == 0: dx = dy = 0.0
        elif fwd: dx, dy = pans[k]
        else: dx, dy = -pans[k + 1][0], -pans[k + 1][1]
        ref = warp(grays[order[j - 1]], dx, dy) if (j > 0 and c.get('use_motion')) else None
        if j == 0: pred = (seed[1], seed[2]); gate = c.get('seed_gate', 40)
        elif pos is not None: pred = (pos[0] + vel[0] + dx, pos[1] + vel[1] + dy); gate = c['gate'] * (1 + 0.5 * lost)
        else: break
        cands = [q for q in candidates(grays[k], ref, c, colors[k] if colors else None) if math.hypot(q['x'] - pred[0], q['y'] - pred[1]) <= gate]
        if last_area and c.get('area_ratio'):
            r = c['area_ratio']; cands = [q for q in cands if last_area / r <= q['area'] <= last_area * r] or cands
        hit = None
        if cands:
            if c.get('pick') == 'score': hit = max(cands, key=lambda q: q['score'])
            else: hit = min(cands, key=lambda q: math.hypot(q['x'] - pred[0], q['y'] - pred[1]))
        if hit:
            if pos is not None and lost == 0:
                nv = (hit['x'] - pos[0] - dx, hit['y'] - pos[1] - dy)
                a = c.get('vel_alpha', 0.5); vel = (a * nv[0] + (1 - a) * vel[0], a * nv[1] + (1 - a) * vel[1])
            pos = (hit['x'], hit['y']); lost = 0; last_area = hit['area']; res[k] = hit
        else:
            lost += 1; pos = pred
            if lost > c.get('max_lost', 6): pos = None
    return res

def track_template(order, colors, c, seed):
    # seed: [frame, x0, y0, x1, y1]; template refreshed every frame, scale searched 0.93..1.05
    res = {}; f0, x0, y0, x1, y1 = seed
    tpl = colors[f0][y0:y1, x0:x1].copy(); box = [x0, y0, x1 - x0, y1 - y0]
    for k in order:
        img = colors[k]; best = None
        for s in (0.93, 0.955, 0.98, 1.0, 1.02, 1.05):
            tw, th = int(tpl.shape[1] * s), int(tpl.shape[0] * s)
            if tw < 12 or th < 8: continue
            t = cv2.resize(tpl, (tw, th))
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2; R = c.get('search', 60)
            sx0, sy0 = int(max(0, cx - tw / 2 - R)), int(max(0, cy - th / 2 - R))
            sx1, sy1 = int(min(img.shape[1], cx + tw / 2 + R)), int(min(img.shape[0], cy + th / 2 + R))
            roi = img[sy0:sy1, sx0:sx1]
            if roi.shape[0] < th or roi.shape[1] < tw: continue
            r = cv2.matchTemplate(roi, t, cv2.TM_CCOEFF_NORMED); _, mv, _, ml = cv2.minMaxLoc(r)
            if best is None or mv > best[0]: best = (mv, sx0 + ml[0], sy0 + ml[1], tw, th)
        mv, bx, by, tw, th = best
        box = [bx, by, tw, th]; tpl = img[by:by + th, bx:bx + tw].copy()
        res[k] = dict(x=bx + tw / 2, y=by + th / 2, len=float(tw), wid=float(th), ang=float('nan'), area=tw * th, score=mv)
    return res

def run(clip):
    c0 = CFG[clip]
    fs = sorted(glob.glob(os.path.join(ROOT, 'frames', clip, '*.jpg')))
    colors = [rd(f) for f in fs]
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in colors]
    pans = [(0.0, 0.0, 1.0)]
    for k in range(1, len(grays)):
        pans.append((0.0, 0.0, 1.0) if c0.get('fixed_camera') else pan_shift(grays[k - 1], grays[k]))
    p2 = [(p[0], p[1]) for p in pans]
    hits = {}
    for part in c0.get('parts', [{}]):
        c = {**c0, **part}; seed = c['seed']; s0 = c.get('start', 0); s1 = c.get('end', len(fs) - 1)
        c['_med'] = np.median(np.stack(grays[s0:s1 + 1]), 0) if c.get('median_bg') else None
        if c.get('mode') == 'template':
            h = track_template(range(seed[0], s1 + 1), colors, c, seed)
            h.update(track_template(range(seed[0], s0 - 1, -1), colors, c, seed))
        else:
            h = track_blob(list(range(seed[0], s1 + 1)), grays, p2, c, seed, colors)
            if seed[0] > s0: h.update(track_blob(list(range(seed[0], s0 - 1, -1)), grays, p2, c, seed, colors))
        hits.update(h)
    for f, x, y in c0.get('manual', []):  # hand-marked by eye on a 40px grid (where the detector loses the plane)
        hits[f] = dict(x=float(x), y=float(y), ang=float('nan'), len=None, wid=None, area=None, manual=True)
    rows = []; px = py = 0.0
    for k in range(len(fs)):
        px += pans[k][0]; py += pans[k][1]; h = hits.get(k)
        rows.append(dict(frame=k, t=k / c0['fps'], panx=px, pany=py, pan_resp=pans[k][2],
                         x=h['x'] if h else None, y=h['y'] if h else None,
                         angle=(None if (not h or math.isnan(h['ang'])) else h['ang']),
                         len=h['len'] if h else None, wid=h['wid'] if h else None, area=h['area'] if h else None,
                         src=('manual' if h and h.get('manual') else ('auto' if h else None))))
    json.dump(rows, open(os.path.join(ROOT, 'work', f'track_{clip}.json'), 'w'))
    print(clip, 'frames', len(rows), 'tracked', len(hits), 'range', min(hits) if hits else None, max(hits) if hits else None)

if __name__ == '__main__':
    for clip in (sys.argv[1:] or list(CFG.keys())):
        run(clip)

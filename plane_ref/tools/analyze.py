# Paper-plane reference analysis: tracks.csv, metrics.json, contact sheets, onion-skin trails, best-clip frames.
import cv2, numpy as np, json, os, glob, math, csv, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, 'work'); OUT = os.path.join(ROOT, 'plane_ref')
CFG = json.load(open(os.path.join(W, 'clips.json'), encoding='utf-8'))
def rd(f): return cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
def wr(f, im, q=82): os.makedirs(os.path.dirname(f), exist_ok=True); cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tofile(f)

# flight windows (frames) checked on the verification sheets; 'world' = camera pan removed is trustworthy
META = {
 'A_FXPV': dict(flight=[(40, 232)], world=True, sheet_step=8),
 'B_5cqw': dict(flight=[(45, 122), (144, 230)], world=False, sheet_step=8),
 'C_h3cX': dict(flight=[(35, 583)], world=False, sheet_step=24, trail_window=(35, 165), trail_world=True),
 'D_6PBU': dict(flight=[(63, 80)], world=True, sheet_step=6, ground=(81, 239)),
 'E_ZtIr': dict(flight=[(88, 140)], world=False, sheet_step=3),
 'F_HK4R': dict(flight=[(52, 74)], world=True, sheet_step=2),
}

def smooth(v, s):
    v = np.asarray(v, float); ok = ~np.isnan(v)
    if ok.sum() < 3: return v
    idx = np.arange(len(v)); vi = np.interp(idx, idx[ok], v[ok])
    k = int(3 * s) | 1; g = cv2.getGaussianKernel(2 * k + 1, s).ravel()
    out = np.convolve(np.pad(vi, k, mode='edge'), g, mode='valid'); out[~ok] = np.nan
    return out

def fold(a):  # axis angle (deg, 180-ambiguous) into -90..90
    return ((a + 90) % 180) - 90

def clean(rows):
    """drop auto points that jump away from their neighbours (5-frame median, in image coords)."""
    xs = np.array([np.nan if r['x'] is None else r['x'] for r in rows]); ys = np.array([np.nan if r['y'] is None else r['y'] for r in rows])
    drop = 0
    for k in range(len(rows)):
        if np.isnan(xs[k]) or rows[k].get('src') == 'manual': continue
        lo, hi = max(0, k - 3), min(len(rows), k + 4)
        nb = [j for j in range(lo, hi) if j != k and not np.isnan(xs[j])]
        if len(nb) < 2: continue
        mx, my = np.median(xs[nb]), np.median(ys[nb])
        steps = [math.hypot(xs[j] - xs[j - 1], ys[j] - ys[j - 1]) for j in range(lo + 1, hi) if not np.isnan(xs[j]) and not np.isnan(xs[j - 1])]
        lim = max(10, 3.5 * (np.median(steps) if steps else 10))
        if math.hypot(xs[k] - mx, ys[k] - my) > lim:
            rows[k]['x'] = rows[k]['y'] = rows[k]['angle'] = rows[k]['len'] = None; rows[k]['dropped'] = True; drop += 1
    return drop

def extrema(t, y, prom):
    """alternating local max/min of y with prominence >= prom (y down = image coords)."""
    ok = ~np.isnan(y); idx = np.where(ok)[0]
    if len(idx) < 5: return []
    ex = []; last = None
    for k in idx[1:-1]:
        a, b, c = y[k - 1], y[k], y[k + 1]
        if np.isnan(a) or np.isnan(c): continue
        if b <= a and b < c: typ = 'top'      # smallest y = highest point
        elif b >= a and b > c: typ = 'bottom'
        else: continue
        if ex and ex[-1][1] == typ:
            if (typ == 'top' and b < y[ex[-1][0]]) or (typ == 'bottom' and b > y[ex[-1][0]]): ex[-1] = (k, typ)
            continue
        if ex and abs(b - y[ex[-1][0]]) < prom:
            continue
        ex.append((k, typ))
    return ex

def analyse(clip):
    c = CFG[clip]; m = META[clip]; fps = c['fps']
    rows = json.load(open(os.path.join(W, f'track_{clip}.json')))
    nd = clean(rows)
    n = len(rows)
    X = np.array([np.nan if r['x'] is None else r['x'] for r in rows]); Y = np.array([np.nan if r['y'] is None else r['y'] for r in rows])
    PX = np.array([r['panx'] for r in rows]); PY = np.array([r['pany'] for r in rows])
    WX, WY = (X - PX, Y - PY) if m['world'] else (X, Y)
    L = np.array([np.nan if r.get('len') is None else r['len'] for r in rows])
    A = np.array([np.nan if r.get('angle') is None else r['angle'] for r in rows])
    res = dict(clip=clip, fps=fps, frames=n, dropped_outliers=nd, coords=('world (pan removed)' if m['world'] else 'image (camera follows plane)'), segments=[])
    for (a, b) in m['flight']:
        seg = dict(start=a, end=b, t0=round(a / fps, 3), t1=round(b / fps, 3), dur=round((b - a) / fps, 2))
        sl = slice(a, b + 1)
        wx, wy = smooth(WX[sl], 1.5), smooth(WY[sl], 1.5)
        vx, vy = np.gradient(wx) * fps, np.gradient(wy) * fps
        sp = np.hypot(vx, vy)
        ln = smooth(L[sl], 3) if clip not in ('E_ZtIr',) else np.full(b - a + 1, np.nan)
        cov = float((~np.isnan(X[sl])).mean())
        seg['tracked_frac'] = round(cov, 2)
        ok = ~np.isnan(sp)
        if 'len_trend' not in seg and (~np.isnan(L[sl])).sum() > 5:
            lv = L[sl]; fi = np.where(~np.isnan(lv))[0]
            seg['len_px_first_last'] = [round(float(np.median(lv[fi[:5]])), 0), round(float(np.median(lv[fi[-5:]])), 0)]
        if not m['world']: ok = np.zeros_like(ok)  # camera follows the plane: image speed/height are camera motion, not flight
        if ok.sum() > 3:
            seg['speed_px_s'] = dict(min=round(float(np.nanpercentile(sp, 5)), 0), median=round(float(np.nanmedian(sp)), 0), max=round(float(np.nanpercentile(sp, 95)), 0))
            bl = sp / ln
            if (~np.isnan(bl)).sum() > 3:
                seg['speed_body_len_s'] = dict(min=round(float(np.nanpercentile(bl, 5)), 1), median=round(float(np.nanmedian(bl)), 1), max=round(float(np.nanpercentile(bl, 95)), 1))
            # speed profile in 4 equal time slices
            q = np.array_split(np.arange(len(sp)), 4)
            seg['speed_quarters_px_s'] = [round(float(np.nanmedian(sp[i])), 0) if (~np.isnan(sp[i])).any() else None for i in q]
            # path angle (direction of motion, y down -> negative = climbing) and nose axis vs path
            path = np.degrees(np.arctan2(vy, vx))
            pf = fold(path); ax = A[sl]
            good = ~np.isnan(ax) & ~np.isnan(pf) & (sp > 30)
            if good.sum() > 3 and np.nanmedian(ln) >= 15:
                d = np.abs(fold(ax[good] - pf[good]))
                seg['axis_vs_path_deg'] = dict(median=round(float(np.median(d)), 1), p80=round(float(np.percentile(d, 80)), 1), n=int(good.sum()))
                seg['axis_angle_deg'] = dict(min=round(float(np.percentile(ax[good], 5)), 0), max=round(float(np.percentile(ax[good], 95)), 0))
            # climb angle of the path (deg above horizontal, + = climbing), whichever way it flies
            climb = np.degrees(np.arctan2(-vy, np.abs(vx)))
            seg['path_climb_deg'] = dict(min=round(float(np.nanpercentile(climb, 5)), 0), max=round(float(np.nanpercentile(climb, 95)), 0))
            # net displacement / drop
            fi = np.where(~np.isnan(wx))[0]
            if len(fi) > 1:
                dx = wx[fi[-1]] - wx[fi[0]]; dy = wy[fi[-1]] - wy[fi[0]]
                seg['net_dx_px'] = round(float(dx), 0); seg['net_drop_px'] = round(float(dy), 0)
                lm = np.nanmedian(ln) if (~np.isnan(ln)).any() else np.nan
                if not np.isnan(lm): seg['net_dx_body'] = round(float(dx / lm), 1); seg['net_drop_body'] = round(float(dy / lm), 1); seg['median_len_px'] = round(float(lm), 1)
            # swoops: extrema of smoothed height
            hy = smooth(WY[sl], max(2, fps * 0.08))
            lm = np.nanmedian(ln) if (~np.isnan(ln)).any() else 20
            ex = extrema(None, hy, prom=max(4, 0.4 * lm))
            seg['height_extrema'] = [dict(frame=a + k, t=round((a + k) / fps, 2), kind=typ, y=round(float(hy[k]), 0)) for k, typ in ex]
            if len(ex) >= 2:
                amps = [abs(hy[ex[i + 1][0]] - hy[ex[i][0]]) for i in range(len(ex) - 1)]
                tops = [k for k, t in ex if t == 'top']
                seg['swoop_amp_px'] = [round(float(v), 0) for v in amps]
                if not np.isnan(lm): seg['swoop_amp_body'] = [round(float(v / lm), 1) for v in amps]
                if len(tops) >= 2: seg['swoop_period_s'] = [round((tops[i + 1] - tops[i]) / fps, 2) for i in range(len(tops) - 1)]
        res['segments'].append(seg)
    if clip == 'D_6PBU':
        g0, g1 = m['ground']; gx = WX[g0:g1 + 1]
        res['ground_slide_px'] = round(float(np.nanmax(gx) - np.nanmin(gx)), 0)
    if clip == 'E_ZtIr':
        e = json.load(open(os.path.join(W, 'e_span.json')))['pts']
        span = [(f, math.hypot(rx - lx, ry - ly), math.degrees(math.atan2(-(ry - ly), rx - lx)), (lx + rx) / 2, (ly + ry) / 2) for f, lx, ly, rx, ry in e]
        res['wingspan'] = [dict(frame=f, t=round(f / fps, 2), span_px=round(s, 0), roll_deg=round(r, 1)) for f, s, r, _, _ in span]
        inv = [1 / s for _, s, _, _, _ in span]; fr = [f for f, *_ in span]
        p = np.polyfit(fr, inv, 1); fit = np.polyval(p, fr); r2 = 1 - np.sum((np.array(inv) - fit) ** 2) / np.sum((np.array(inv) - np.mean(inv)) ** 2)
        res['distance_ratio'] = round(span[0][1] / span[-1][1], 2); res['inv_span_linear_r2'] = round(float(r2), 3)
        for f, s, r, cx, cy in span:  # use hand-read wing centre as the track for E
            rows[f]['x'] = cx; rows[f]['y'] = cy; rows[f]['len'] = s; rows[f]['angle'] = -r; rows[f]['src'] = 'manual'
        for k in range(n):
            if k not in fr: rows[k]['x'] = rows[k]['y'] = rows[k]['len'] = rows[k]['angle'] = None
    if clip == 'F_HK4R':
        rt = [(r['frame'], r['x'], r['y']) for r in rows if r['x'] is not None and r['frame'] < 100]
        sm = [(r['frame'], r['x'], r['y']) for r in rows if r['x'] is not None and r['frame'] >= 150]
        # slow-motion factor: for each slow frame, real-time frame with nearest position along the path
        pairs = []
        for f, x, y in sm:
            best = min(rt, key=lambda q: math.hypot(q[1] - x, q[2] - y))
            if math.hypot(best[1] - x, best[2] - y) < 6: pairs.append((best[0], f))
        if len(pairs) > 5:
            p = np.polyfit([q[0] for q in pairs], [q[1] for q in pairs], 1); res['slowmo_factor'] = round(float(p[0]), 2)
    return res, rows

def contact_sheet(clip, rows, step, path):
    fs = sorted(glob.glob(os.path.join(ROOT, 'frames', clip, '*.jpg'))); fps = CFG[clip]['fps']
    a, b = META[clip]['flight'][0][0], META[clip]['flight'][-1][1]
    if clip == 'D_6PBU': b = 200
    ks = list(range(max(0, a - step), min(len(fs) - 1, b + step) + 1, step))
    tiles = []
    for k in ks:
        im = rd(fs[k]); r = rows[k]
        if r['x'] is not None:
            cv2.circle(im, (int(r['x']), int(r['y'])), int(max(r['len'] or 12, 12) * 0.7 + 6), (0, 230, 255), 2)
        cv2.rectangle(im, (0, 0), (250, 34), (0, 0, 0), -1)
        cv2.putText(im, f'f{k}  {k / fps:5.2f}s', (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(cv2.resize(im, (320, int(im.shape[0] * 320 / im.shape[1])), interpolation=cv2.INTER_AREA))
    cols = 6
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    wr(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), 80)

def strip_E(rows, fs, path):
    # E is filmed from behind and the camera follows: show the hand-read frames side by side at one scale, wingtip line drawn
    tiles = []
    for k in range(88, 141, 4):
        im = rd(fs[k]); r = rows[k]
        if r['x'] is None: continue
        cx, cy, sp, ang = r['x'], r['y'], r['len'], math.radians(-r['angle'])
        dx, dy = math.cos(ang) * sp / 2, -math.sin(ang) * sp / 2
        cv2.line(im, (int(cx - dx), int(cy + dy)), (int(cx + dx), int(cy - dy)), (0, 0, 255), 2, cv2.LINE_AA)
        crop = im[int(cy) - 110:int(cy) + 90, int(cx) - 160:int(cx) + 160].copy()
        cv2.putText(crop, f'{k / 24:.2f}s span {sp:.0f}px', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(crop)
    cols = 7
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    wr(path, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), 85)

def trail(clip, rows, path):
    """onion skin: the plane cut out every few frames and pasted at its (world) position on a stitched background."""
    c = CFG[clip]; m = META[clip]; fps = c['fps']
    fs = sorted(glob.glob(os.path.join(ROOT, 'frames', clip, '*.jpg')))
    if clip == 'E_ZtIr': return strip_E(rows, fs, path)
    segs = [m['trail_window']] if 'trail_window' in m else m['flight']; ks = [k for a, b in segs for k in range(a, b + 1) if rows[k]['x'] is not None]
    m = {**m, 'world': m.get('trail_world', m['world'])}
    if clip == 'D_6PBU': ks += [k for k in range(81, 200) if rows[k]['x'] is not None]
    h, w = rd(fs[0]).shape[:2]
    if m['world']:
        ox = np.array([-r['panx'] for r in rows]); oy = np.array([-r['pany'] for r in rows])
    else:
        ox = np.zeros(len(rows)); oy = np.zeros(len(rows))
    fr = range(min(ks), max(ks) + 1)
    x0 = int(math.floor(min(ox[k] for k in fr))); y0 = int(math.floor(min(oy[k] for k in fr)))
    x1 = int(math.ceil(max(ox[k] for k in fr))) + w; y1 = int(math.ceil(max(oy[k] for k in fr))) + h
    CW, CH = x1 - x0, y1 - y0
    # background: median of a few frames placed at their offsets (plane mostly removed by the median)
    sel = list(fr)[::max(1, len(fr) // 25)]
    if not m['world']: sel = [min(ks)]  # camera follows: one frame as the backdrop, path in image coords
    acc = np.zeros((len(sel), CH, CW, 3), np.uint8); msk = np.zeros((len(sel), CH, CW), bool)
    for i, k in enumerate(sel):
        im = rd(fs[k]); tx, ty = int(round(ox[k] - x0)), int(round(oy[k] - y0))
        acc[i, ty:ty + h, tx:tx + w] = im; msk[i, ty:ty + h, tx:tx + w] = True
    bg = np.zeros((CH, CW, 3), np.float32)
    cnt = msk.sum(0)
    for ch in range(3):
        v = acc[..., ch].astype(np.float32); v[~msk] = np.nan
        with np.errstate(all='ignore'): bg[..., ch] = np.nan_to_num(np.nanmedian(v, 0), nan=40)
    canvas = (bg * 0.55).astype(np.uint8)  # darken so the cut-outs read
    if not m['world'] and clip == 'C_h3cX':
        canvas[:] = (canvas * 0.6).astype(np.uint8)
    # path line
    pts = [(int(rows[k]['x'] + ox[k] - x0), int(rows[k]['y'] + oy[k] - y0)) for k in sorted(ks)]
    every = max(1, int(round(fps / 6)))  # ~6 cut-outs per second
    for k in sorted(ks)[::every]:
        r = rows[k]; im = rd(fs[k]); R = int(max(r['len'] or 14, 14) * 0.75 + 4)
        if clip == 'E_ZtIr': R = int(r['len'] * 0.55)
        cx, cy = int(r['x']), int(r['y'])
        xa, ya, xb, yb = max(0, cx - R), max(0, cy - R), min(w, cx + R), min(h, cy + R)
        patch = im[ya:yb, xa:xb].astype(np.float32)
        yy, xx = np.mgrid[ya:yb, xa:xb]; al = np.clip(1.2 - np.hypot(xx - cx, yy - cy) / R, 0, 1)[..., None]
        tx, ty = int(xa + ox[k] - x0), int(ya + oy[k] - y0)
        tgt = canvas[ty:ty + patch.shape[0], tx:tx + patch.shape[1]].astype(np.float32)
        if tgt.shape != patch.shape: continue
        canvas[ty:ty + patch.shape[0], tx:tx + patch.shape[1]] = (tgt * (1 - al) + patch * al).astype(np.uint8)
    for i in range(1, len(pts)):
        if abs(sorted(ks)[i] - sorted(ks)[i - 1]) <= 6: cv2.line(canvas, pts[i - 1], pts[i], (0, 200, 255), 1, cv2.LINE_AA)
    for i, k in enumerate(sorted(ks)):
        if k % int(round(fps / 2)) == 0:  # tick every 0.5 s
            cv2.circle(canvas, pts[i], 3, (0, 0, 255), -1)
            cv2.putText(canvas, f'{k / fps:.1f}s', (pts[i][0] + 5, pts[i][1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    note = 'world coords (camera pan removed)' if m['world'] else 'image coords (camera follows the plane)'
    if 'trail_window' in m: note += f"  frames {m['trail_window'][0]}-{m['trail_window'][1]} only (steady part)"
    cv2.putText(canvas, f'{clip}  {note}  red dot = every 0.5 s', (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if canvas.shape[1] > 1600: canvas = cv2.resize(canvas, (1600, int(canvas.shape[0] * 1600 / canvas.shape[1])), interpolation=cv2.INTER_AREA)
    wr(path, canvas, 85)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    allm = {}; csvrows = []
    for clip in META:
        res, rows = analyse(clip); allm[clip] = res
        for r in rows:
            if r['x'] is None: continue
            csvrows.append([clip, r['frame'], round(r['t'], 4), round(r['x'], 1), round(r['y'], 1),
                            '' if r.get('angle') is None else round(r['angle'], 1), '' if r.get('len') is None else round(r['len'], 1),
                            round(r['panx'], 1), round(r['pany'], 1), r.get('src') or 'auto'])
        contact_sheet(clip, rows, META[clip]['sheet_step'], os.path.join(OUT, 'sheets', f'{clip}_contact.jpg'))
        trail(clip, rows, os.path.join(OUT, 'trails', f'{clip}_trail.jpg'))
        print(clip, 'done')
    with open(os.path.join(OUT, 'tracks.csv'), 'w', newline='', encoding='utf-8') as f:
        wcsv = csv.writer(f); wcsv.writerow(['clip', 'frame', 't', 'x', 'y', 'angle', 'len', 'panx', 'pany', 'src']); wcsv.writerows(csvrows)
    json.dump(allm, open(os.path.join(OUT, 'metrics.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))

# Pass 2: cuts from frames.csv -> cuts.csv, shots.csv
import csv, sys, numpy as np
fr = list(csv.DictReader(open(sys.argv[1])))
outdir = sys.argv[2]
fps = 30000 / 1001
n = len(fr)
hd = np.array([float(r['histdiff'] or 0) for r in fr])
ad = np.array([float(r['absdiff'] or 0) for r in fr])
import os
EXCL = {int(x) for x in os.environ.get('EXCL','').split(',') if x}  # checked by eye: same camera, light flash / LED fade, not a cut
cuts = [0]
for i in range(1, n):
    lo, hi = max(1, i - 15), min(n, i + 16)
    med = np.median(np.r_[ad[lo:i], ad[i + 1:hi]]) if hi - lo > 2 else 0
    hard = (hd[i] > 0.30 and ad[i] > max(8.0, 3.0 * med)) or (hd[i] > 0.45)
    if hard and i not in EXCL and i - cuts[-1] >= 5:
        cuts.append(i)
FORCE = [int(x) for x in os.environ.get('FORCE','').split(',') if x]  # dissolve midpoints found by dissolves.py, checked by eye
cuts = sorted(set(cuts) | set(FORCE))
bounds = list(zip(cuts, cuts[1:] + [n]))

def tc(f):
    s = f / fps
    return f"{int(s // 60):02d}:{s % 60:06.3f}"

def col(name, a, b):
    v = [float(fr[i][name]) for i in range(a, b) if fr[i][name] != '']
    return v

with open(f'{outdir}/cuts.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['shot', 'start_frame', 'end_frame_incl', 'start_s', 'end_s', 'start_tc', 'end_tc', 'dur_s', 'frames'])
    for k, (a, b) in enumerate(bounds, 1):
        w.writerow([k, a, b - 1, round(a / fps, 3), round(b / fps, 3), tc(a), tc(b), round((b - a) / fps, 3), b - a])

keys = ['shot', 'start_frame', 'end_frame_incl', 'start_s', 'end_s', 'dur_s', 'frames',
        'absdiff_mean', 'absdiff_max',
        'flow_dx_mean', 'flow_dy_mean', 'flow_mag_mean', 'flow_dir_deg', 'flow_speed',
        'edge_dx_mean', 'edge_dy_mean', 'edge_mag_mean', 'edge_dir_deg', 'edge_speed',
        'luma_mean', 'luma_p99_mean', 'luma_max']
with open(f'{outdir}/shots.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(keys)
    for k, (a, b) in enumerate(bounds, 1):
        a1 = a + 1 if b - a > 2 else a  # skip the cut frame itself for motion stats
        m = lambda c: float(np.mean(col(c, a1, b))) if col(c, a1, b) else 0.0
        dx, dy = m('flow_dx_med'), m('flow_dy_med')
        ex, ey = m('edge_dx_med'), m('edge_dy_med')
        ads = col('absdiff', a1, b) or [0]
        row = [k, a, b - 1, round(a / fps, 3), round(b / fps, 3), round((b - a) / fps, 3), b - a,
               np.mean(ads), np.max(ads),
               dx, dy, m('flow_mag_mean'), np.degrees(np.arctan2(-dy, dx)) % 360, np.hypot(dx, dy),
               ex, ey, m('edge_mag_mean'), np.degrees(np.arctan2(-ey, ex)) % 360, np.hypot(ex, ey),
               m('luma_mean'), m('luma_p99'), max(int(fr[i]['luma_max']) for i in range(a, b))]
        w.writerow([round(x, 3) if isinstance(x, (float, np.floating)) else x for x in row])
print('shots', len(bounds))

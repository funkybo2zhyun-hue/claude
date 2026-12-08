# 03-2 test: concat parts -> lossless full + 1980x720 preview; stills; 100% edge crops; every-frame step stats at full res
import subprocess, numpy as np, cv2, os, json
E = 'E:/gugak_tmp/v03_03'; O = 'C:/gl/v03/p03/report'; os.makedirs(O, exist_ok=True)
with open(f'{E}/parts.txt', 'w') as f: f.write(f"file '{E}/p0.mkv'\nfile '{E}/p1.mkv'\n")
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', f'{E}/parts.txt', '-c', 'copy', f'{E}/test10s.mkv'], check=True)
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', f'{E}/test10s.mkv', '-vf', 'scale=1980:720:flags=lanczos', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                '-x264-params', 'intra-refresh=1:keyint=120:ipratio=1.0:pbratio=1.0', '-movflags', '+faststart', '-r', '60', f'{O}/v03_03_test10s_1980x720.mp4'], check=True)
W, H = 2640, 960; fs = W * H * 3
pr = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', f'{E}/test10s.mkv', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
prev = None; n = 0; steps = []; mx = 0; keep = {}; regions = {'boat': (560, 740, 1820, 2220), 'seam670': (380, 960, 640, 700), 'bottom': (900, 960, 0, 2640), 'left': (0, 960, 0, 40), 'right': (0, 960, 2600, 2640), 'top': (0, 40, 0, 2640), 'horizon': (400, 445, 0, 2640)}
reg_step = {k: [] for k in regions}
while True:
    b = pr.stdout.read(fs)
    if len(b) < fs: break
    x = np.frombuffer(b, np.uint8).reshape(H, W, 3)
    mx = max(mx, int(x.max()))
    if n in (0, 300, 599): keep[n] = x.copy()
    if n in (0, 1, 2, 3, 297, 298, 299, 300, 301, 302): keep[n] = x.copy()
    if prev is not None:
        d = np.abs(x.astype(np.int16) - prev.astype(np.int16))
        steps.append(float(d.mean()))
        for k, (y0, y1, x0, x1) in regions.items(): reg_step[k].append(float(np.percentile(d[y0:y1, x0:x1].max(2), 99.9)))
    prev = x; n += 1
steps = np.array(steps)
st = {'frames': n, 'max_value': mx, 'step_mean': round(float(steps.mean()), 3), 'step_max': round(float(steps.max()), 3), 'step_max_at': int(steps.argmax()) + 1,
      'step_p99_over_median': round(float(np.percentile(steps, 99) / np.median(steps)), 3),
      'part_join_step_300': round(float(steps[299]), 3), 'neighbour_steps_298_301': [round(float(v), 3) for v in steps[297:301]],
      'region_p99.9_step_max': {k: round(max(v), 1) for k, v in reg_step.items()}, 'region_p99.9_step_median': {k: round(float(np.median(v)), 1) for k, v in reg_step.items()}}
json.dump(st, open(f'{O}/stats.json', 'w'), indent=1); print(json.dumps(st, indent=1))
for k in (0, 300, 599): cv2.imwrite(f'{O}/still_f{k:03d}.jpg', keep[k], [cv2.IMWRITE_JPEG_QUALITY, 93])
# 100% crops: boat, seam over water, bottom edge, right edge (shore), moon, mist edge
cr = {'boat': (560, 740, 1800, 2240), 'seam670_water': (700, 900, 560, 780), 'bottom_edge': (880, 960, 800, 1400), 'right_shore': (360, 480, 2320, 2640), 'moon': (130, 280, 1010, 1180), 'mist_left': (230, 430, 0, 440)}
for k, (y0, y1, x0, x1) in cr.items():
    rows = [keep[f][y0:y1, x0:x1] for f in (0, 300, 599)]
    cv2.imwrite(f'{O}/crop100_{k}.png', np.vstack([np.pad(r, ((0, 3), (0, 0), (0, 0)), constant_values=255) for r in rows]))

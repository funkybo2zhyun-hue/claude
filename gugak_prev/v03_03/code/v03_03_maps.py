# 03-2: element / cutout map for the report (labelled overlay on the plate) + boat matte sheet
import numpy as np, cv2, os
E = 'E:/gugak_tmp/v03_03'; O = os.environ.get('OUT', 'C:/gl/v03/p03/report'); os.makedirs(O, exist_ok=True)
p = cv2.imread('C:/gl/v03/up/03-2_plate.png').astype(np.float32); H, W = p.shape[:2]; YH = 421
Z = np.load(f'{E}/cache.npz')
a2 = np.load(f'{E}/boat_a2.npy'); al = Z['al']; K = Z['K']; lab = Z['lab']; bigm = Z['bigm']
o = p * 0.45
def tint(m, col, k=0.6):
    global o
    o = o * (1 - k * m[..., None]) + np.array(col, np.float32) * (k * m[..., None]) + p * 0.55 * k * m[..., None] * 0
alm = np.zeros((H, W), np.float32); alm[:YH] = al
tint(alm, (255, 170, 60), 0.55)                                   # mist (blue-ish in BGR = 255,170,60)
gl_small = ((lab > 0) & (bigm < 0.5)).astype(np.float32); tint(gl_small, (60, 230, 255), 0.7)   # single glints (yellow)
tint((bigm > 0.5).astype(np.float32), (40, 140, 255), 0.55)       # glade (orange)
tint(np.clip(K, 0, 1), (90, 220, 90), 0.6)                          # static keep: moon + far shore (green)
tint(np.clip(a2, 0, 1), (60, 60, 255), 0.85)                        # boat (red)
o = np.clip(o, 0, 255).astype(np.uint8)
for c in (670, 1332, 1992): cv2.line(o, (c, 0), (c, H), (255, 0, 255), 2)
cv2.line(o, (0, YH), (W, YH), (255, 255, 255), 1)
F = cv2.FONT_HERSHEY_SIMPLEX
def lab_(t, x, y, col): cv2.putText(o, t, (x, y), F, 1.0, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(o, t, (x, y), F, 1.0, col, 2, cv2.LINE_AA)
lab_('MIST: alpha vs clean sky, density drifts L (30/37/40 px/s)', 30, 60, (255, 200, 120))
lab_('MOON + FAR SHORE: static, halo breathes 2/T', 1180, 120, (120, 240, 120))
lab_('GLADE: watershed cells twinkle (16-48/T) + swell 45/T', 700, 560, (80, 170, 255))
lab_('SINGLE GLINTS: each its own twinkle', 60, 720, (100, 240, 255))
lab_('BOAT: diff-key matte, bob/roll/sway in place, reflection, wake rings', 1250, 780, (120, 120, 255))
lab_('PANEL SEAMS: static top layer (magenta)', 30, 930, (255, 120, 255))
lab_('horizon y=421', 2380, 410, (255, 255, 255))
cv2.imwrite(f'{O}/element_map.jpg', o, [cv2.IMWRITE_JPEG_QUALITY, 90])
# boat matte sheet: plate | alpha | over grey
y0, y1, x0, x1 = 560, 720, 1840, 2200
pm = np.load(f'{E}/boat_pm2.npy')
comp = pm + (1 - a2[..., None]) * 160.0
sheet = np.vstack([np.clip(p[y0:y1, x0:x1], 0, 255).astype(np.uint8), cv2.cvtColor((a2[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), np.clip(comp[y0:y1, x0:x1], 0, 255).astype(np.uint8)])
cv2.imwrite(f'{O}/boat_cutout_x2.png', cv2.resize(sheet, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
print('ok')

# H5 in-focus foreground matte (plate 1808x656): everything below the fence top rail + SAM2 objects
# (shelter frame without its glass, LED board, stop pole, sign pole, street lamp, cafe, grass/reeds tufts)
import numpy as np, cv2
P = cv2.imread('../h5tc/H5_v18.png'); H, W = P.shape[:2]
z = np.load('fg_sam.npz')


def fillholes(p):
    # SAM leaves holes inside solid objects (bright poster text, board face): fill every hole not connected to the
    # frame border, keep the soft outer edge. (Not for the lamp: its arm brace gap really shows sky.)
    b = (p > 0.5).astype(np.uint8); n, lab = cv2.connectedComponents(1 - b, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    holes = (b == 0) & ~np.isin(lab, border)
    p = p.copy(); p[holes] = 1.0; return p


g = lambda k: fillholes(z[k].astype(np.float32)) if k in ('shelter', 'ledboard', 'stoppole', 'cafe') else z[k].astype(np.float32)
RAIL = 455
yy = np.mgrid[0:H, 0:W][0].astype(np.float32)
ground = np.clip(yy - RAIL + 1.0, 0, 1)                       # rail and below: in focus
glass = ((g('glassL') > 0.5) | (g('glassR') > 0.5)).astype(np.uint8)
x0, y0, w, h = cv2.boundingRect(glass)
print('glass bbox', x0, y0, x0 + w, y0 + h)
G = np.zeros((H, W), np.float32); G[277:RAIL, 427:737] = 1      # panes (measured): background seen through glass
G[403:424] = 0; G[:, 561:566] = 0; G[:, 613:619] = 0          # frame bar and pane edges stay sharp (shelter)
shelter = np.clip(g('shelter') * 1.0, 0, 1) * (1 - G)
objs = [shelter] + [g(k) for k in ('ledboard', 'stoppole', 'polesign', 'lamp', 'cafe')]
# vegetation tufts that rise above the rail (SAM zones from r2 at 2640x960)
Z = np.load('../r2/h5/zones.npz')
veg = np.zeros((H, W), np.float32)
for k in ('grassL', 'reeds', 'bush'):
    veg = np.maximum(veg, cv2.resize(Z[k].astype(np.float32), (W, H), interpolation=cv2.INTER_AREA))
veg[:400] = 0
objs.append(veg)
def alpha(o):
    # SAM logit-prob -> ~1px soft edge on the outline only; everything 2px inside the outline is solid
    soft = np.clip((o - 0.5) * 4 + 0.5, 0, 1)
    inner = cv2.erode((o > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return np.maximum(soft, inner)


objs = [alpha(o) for o in objs]
fg = ground.copy()
for o in objs:
    fg = np.maximum(fg, o)
np.save('fg_alpha_plate.npy', fg.astype(np.float32))
ob = np.zeros((H, W), np.float32)
for o in objs: ob = np.maximum(ob, o)
np.save('obj_alpha_plate.npy', ob)
np.save('glass_plate.npy', G)
ov = P.astype(np.float32); ov = ov * (1 - 0.55 * fg[..., None]) + np.array([0, 0, 255.]) * 0.55 * fg[..., None]
ov = ov.astype(np.uint8)
cv2.imwrite('qc/fg_ov.png', cv2.resize(ov, (1320, 480), interpolation=cv2.INTER_AREA))
for n, (a, b, c, d) in {'a': (150, 180, 800, 470), 'b': (760, 60, 1100, 470), 'c': (1380, 0, 1808, 470), 'd': (0, 380, 450, 470)}.items():
    cv2.imwrite(f'qc/fg_ov_{n}.png', cv2.resize(ov[b:d, a:c], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))

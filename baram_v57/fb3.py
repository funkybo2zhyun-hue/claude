# Real 3D feathers in Blender (cloud bpy, Cycles CPU): rachis + hundreds of barb curves per feather,
# downy base, vane splits, translucent material; same per-feather fall physics as v49.
import bpy, numpy as np, math, os, sys
from mathutils import Matrix
W, H = int(os.environ.get('W', 2640)), int(os.environ.get('H', 960))
FPS = int(os.environ.get('FPS', 30)); L = 16*60/34.0; NF = int(round(L*FPS))
F = 1500*W/2640.0; N = int(os.environ.get('N', 110)); NV = 10
rng = np.random.default_rng(21)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
if os.environ.get('GPU'):
    _cp = bpy.context.preferences.addons['cycles'].preferences
    for _t in ('OPTIX', 'CUDA'):
        try:
            _cp.compute_device_type = _t; _cp.get_devices()
            if any(d.type == _t for d in _cp.devices):
                for d in _cp.devices: d.use = d.type == _t
                sc.cycles.device = 'GPU'; break
        except Exception: pass
    print('render device', sc.cycles.device, _cp.compute_device_type)
sc.cycles.samples = int(os.environ.get('SPP', 48)); sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.resolution_percentage = 100
sc.render.film_transparent = True; sc.render.fps = FPS
sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
sc.view_settings.view_transform = os.environ.get('VIEW', 'Standard')
sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
sc.cycles.max_bounces = 4; sc.cycles.transmission_bounces = 4
w = bpy.data.worlds.new('W'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.02, 0.035, 0.07, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6

cd = bpy.data.cameras.new('C'); cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36; cd.lens = F/W*36
cd.dof.use_dof = True; cd.dof.focus_distance = float(os.environ.get('FOCUS', 13.0)); cd.dof.aperture_fstop = float(os.environ.get('FSTOP', 2.0))
cam = bpy.data.objects.new('C', cd); sc.collection.objects.link(cam); sc.camera = cam
cam.location = (0, 0, 0); cam.rotation_euler = (0, 0, 0)          # looks down -Z, Y up

def sun(name, rot, e, col, ang=5):
    ld = bpy.data.lights.new(name, 'SUN'); ld.energy = e; ld.color = col; ld.angle = math.radians(ang)
    o = bpy.data.objects.new(name, ld); sc.collection.objects.link(o); o.rotation_euler = rot
# moon behind the feathers, slightly above, shining toward camera (+Z)
sun('Moon', (math.radians(180-float(os.environ.get('MA', 25))), 0, 0), float(os.environ.get('MOON', 6.0)), (0.86, 0.92, 1.0), 3)
sun('Key', (math.radians(float(os.environ.get('KX', 35))), math.radians(float(os.environ.get('KY', -30))), 0), float(os.environ.get('KEY', 3.2)), (0.80, 0.88, 1.0), 8)   # upper-left front
sun('Rim', (math.radians(160), math.radians(35), 0), float(os.environ.get('RIM', 2.0)), (0.7, 0.85, 1.0), 6)

if os.environ.get('DOORL'):
    _pl = bpy.data.lights.new('Door', 'POINT'); _pl.energy = float(os.environ['DOORL']); _pl.color = (1.0, 0.9, 0.76); _pl.shadow_soft_size = 1.5
    _po = bpy.data.objects.new('Door', _pl); sc.collection.objects.link(_po); _po.location = (0, -(300*H/480-H/2)/F*58, -58)
# broad glossy-only softbox above/in front: its reflection is the satin sheen sliding over each cupped vane as it rocks
_ld = bpy.data.lights.new('Sheen', 'AREA'); _ld.shape = 'RECTANGLE'; _ld.size = float(os.environ.get('SHS', 14)); _ld.size_y = float(os.environ.get('SHSY', 6)); _ld.energy = float(os.environ.get('SHE', 6000)); _ld.color = (0.85, 0.92, 1.0)
_so = bpy.data.objects.new('Sheen', _ld); sc.collection.objects.link(_so); _so.location = (0, float(os.environ.get('SHY', 3)), float(os.environ.get('SHZ', 6)))
_so.rotation_euler = (math.radians(float(os.environ.get('SHA', 20))), 0, 0); _so.visible_diffuse = False; _so.visible_transmission = False
def mat():
    m = bpy.data.materials.new('Feather'); m.use_nodes = True; nt = m.node_tree; N_ = nt.nodes; Lk = nt.links
    for n in list(N_): N_.remove(n)
    o = N_.new('ShaderNodeOutputMaterial'); mix = N_.new('ShaderNodeMixShader'); mix.inputs[0].default_value = 0.45
    d = N_.new('ShaderNodeBsdfDiffuse'); d.inputs[0].default_value = (0.92, 0.93, 0.95, 1)
    tr = N_.new('ShaderNodeBsdfTranslucent'); tr.inputs[0].default_value = (0.95, 0.96, 1.0, 1)
    gl = N_.new('ShaderNodeBsdfGlossy'); gl.inputs[0].default_value = (1, 1, 1, 1); gl.inputs[1].default_value = 0.35
    mix2 = N_.new('ShaderNodeMixShader'); mix2.inputs[0].default_value = 0.12
    Lk.new(d.outputs[0], mix.inputs[1]); Lk.new(tr.outputs[0], mix.inputs[2])
    Lk.new(mix.outputs[0], mix2.inputs[1]); Lk.new(gl.outputs[0], mix2.inputs[2]); Lk.new(mix2.outputs[0], o.inputs[0])
    return m
MAT = mat()
RMAT = mat(); RMAT.name = 'Rachis'; RMAT.node_tree.nodes['Mix Shader.001'].inputs[0].default_value = 0.35
DMAT = mat(); DMAT.name = 'Down'; DMAT.node_tree.nodes['Mix Shader'].inputs[0].default_value = 0.7; DMAT.node_tree.nodes['Mix Shader.001'].inputs[0].default_value = 0.0

def feather_curves(seed):
    r = np.random.default_rng(seed)
    Lf = 1.0; curl = r.uniform(-0.25, 0.25); cup = r.uniform(0.06, 0.14); maxw = r.uniform(0.24, 0.32)
    asym = r.uniform(0.6, 0.85)                       # flight-feather asymmetry: one vane narrower
    down = r.uniform(0.18, 0.3)                       # downy base fraction
    def rach(t):                                      # rachis centreline, gently bowed
        return np.array([curl*0.12*t*t, (t-0.5)*Lf, -0.05*math.sin(math.pi*t)*Lf])
    strands = []; radii = []
    # rachis
    ts = np.linspace(0.0, 1.0, 24); strands.append(np.array([rach(t) for t in ts])); radii.append(np.linspace(0.010, 0.0015, 24))
    nb = int(r.integers(220, 260))
    split = r.random(nb) < 0.06                       # splits: little gaps in the vane
    for side in (-1, 1):
        wside = maxw*(1.0 if side > 0 else asym)
        phase = 0.0
        for i in range(nb):
            t = 0.02+0.97*i/nb+r.uniform(-0.002, 0.002)
            if split[i]: phase += r.uniform(0.05, 0.15)
            prof = math.sin(math.pi*min(1, (t+0.06)/1.06))**0.6*(1-0.55*t**3)
            base = rach(t)
            fluffy = t < down
            ln = wside*prof*(r.uniform(0.9, 1.1) if not fluffy else r.uniform(0.7, 1.4))
            ang = math.radians(r.uniform(38, 50) + (25 if fluffy else 0)) - phase*0.3
            npts = 6
            pts = []
            for k in range(npts):
                s = k/(npts-1)
                # barb sweeps out sideways and toward the tip, curving tipward more at the end (like real barbs)
                a = ang - s*math.radians(14 if not fluffy else -10)
                x = side*ln*s*math.sin(a)*(1 if not fluffy else 1)
                y = ln*s*math.cos(a)*0.85
                z = cup*(ln*s/maxw)**2*0.6*Lf
                if fluffy:
                    x += r.normal(0, 0.012)*s; y += r.normal(0, 0.012)*s; z += r.normal(0, 0.02)*s
                pts.append(base+np.array([x, y, z]))
            strands.append(np.array(pts)); radii.append(np.linspace(0.003 if fluffy else 0.0042, 0.0012, npts))
            if fluffy and r.random() < 0.8:          # extra wisps on the down
                for _ in range(2):
                    sp = base+np.cumsum(r.normal(0, 0.018, (5, 3)), 0)+np.linspace(0, 1, 5)[:, None]*np.array([side*ln*0.8, 0.02, 0])
                    strands.append(sp); radii.append(np.linspace(0.0012, 0.0004, 5))
    return strands, radii

def make_curves(name, strands, radii):
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([len(s) for s in strands])
    P = np.concatenate(strands).astype(np.float32); R = np.concatenate(radii).astype(np.float32)
    cv.attributes['position'].data.foreach_set('vector', P.ravel())
    if 'radius' not in cv.attributes: cv.attributes.new('radius', 'FLOAT', 'POINT')
    cv.attributes['radius'].data.foreach_set('value', R)
    cv.materials.append(MAT)
    return cv


def image_feather(path, seed):
    import cv2
    r = np.random.default_rng(seed)
    im = cv2.imread(path).astype(np.float32)/255
    a = np.clip((im.max(2)-0.04)/0.55, 0, 1)
    ys, xs = np.where(a > .05); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    im, a = im[y0:y1+1, x0:x1+1], a[y0:y1+1, x0:x1+1]; h, w_ = a.shape
    col = np.clip(im/np.maximum(a[..., None], 1e-3), 0, 1); col = 0.2*col+0.8*col.mean(2, keepdims=True)
    rgba = np.dstack([col[..., ::-1], a])[::-1].copy()        # Blender images bottom-up, RGB
    img = bpy.data.images.new(f'tex{seed}', w_, h, alpha=True); img.pixels.foreach_set(rgba.astype(np.float32).ravel()); img.pack()
    cx = (a*np.arange(w_)).sum(1)/np.maximum(a.sum(1), 1e-3); cx = np.convolve(np.pad(cx, 30, mode='edge'), np.ones(61)/61, 'valid')
    lum = cv2.GaussianBlur(im.max(2), (0, 0), 1.5)-cv2.GaussianBlur(im.max(2), (0, 0), 6)   # barb ridges
    gy, gx = 220, max(int(220*w_/h), 40)
    asp = w_/h; verts = []; uvs = []; keep = np.zeros((gy, gx), bool)
    sag = r.uniform(0.30, 0.42); bend = r.uniform(0.10, 0.18)*r.choice([-1, 1]); tw = r.uniform(0.35, 0.6)*r.choice([-1, 1])
    curl = r.uniform(0.25, 0.4)                                # outer barbs curl further out of the plane
    def surf(u, v):
        px, py = min(int(u*(w_-1)), w_-1), min(int((1-v)*(h-1)), h-1)
        uu = (px-cx[py])/(w_/2); xr = (cx[py]/w_-0.5)*asp
        x = (u-0.5)*asp; y = v-0.5
        z = asp/2*(sag*uu*uu + curl*max(0, abs(uu)-0.55)**2/0.45**2*0.5) + bend*(2*v-1)**2 + 0.012*np.exp(-(uu*8)**2) + 0.006*lum[py, px]
        th = tw*(v-0.5); dx = x-xr; zc = bend*(2*v-1)**2
        x, z = xr+dx*np.cos(th)-(z-zc)*np.sin(th), zc+dx*np.sin(th)+(z-zc)*np.cos(th)
        return (x, y, z)
    for j in range(gy+1):
        for i in range(gx+1):
            u, v = i/gx, j/gy
            verts.append(surf(u, v)); uvs.append((u, v))
    for j in range(gy):
        for i in range(gx):
            px, py = min(int((i+.5)/gx*(w_-1)), w_-1), min(int((1-(j+.5)/gy)*(h-1)), h-1)
            keep[j, i] = a[max(py-2, 0):py+3, max(px-2, 0):px+3].max() > 0.03
    # rachis tube along the alpha centre line, thick at the quill (top of the photo = v 1)
    rv, rf = [], []; NS = 8; vs = [v for v in np.linspace(0, 1, 80) if a[min(int((1-v)*(h-1)), h-1)].max() > .05]
    for k, v in enumerate(vs):
        py = min(int((1-v)*(h-1)), h-1); c = surf(cx[py]/w_, v); rad = 0.0016+0.0055*v**1.5
        for m_ in range(NS):
            ang = 2*np.pi*m_/NS; rv.append((c[0]+rad*np.cos(ang), c[1], c[2]+rad*np.sin(ang)))
    for k in range(len(vs)-1):
        for m_ in range(NS): rf.append((k*NS+m_, k*NS+(m_+1) % NS, (k+1)*NS+(m_+1) % NS, (k+1)*NS+m_))
    rme = bpy.data.meshes.new(f'rach{seed}'); rme.from_pydata(rv, [], rf); rme.update()
    for poly in rme.polygons: poly.use_smooth = True
    rme.materials.append(RMAT)
    # downy fluff: 3D curly strands out of the rachis where the photo has down (upper part), all directions incl. out of plane
    strands, radii = [], []
    dv0, dv1 = r.uniform(.6, .7), r.uniform(.86, .93)
    for _ in range(int(os.environ.get('NDOWN', 900))):
        v = r.uniform(dv0, dv1); py = min(int((1-v)*(h-1)), h-1); base = np.array(surf(cx[py]/w_, v))
        side = r.choice([-1, 1]); ln = r.uniform(.04, .12)*(1.2-0.6*abs((v-dv0)/(dv1-dv0)-.4))
        d = np.array([side*r.uniform(.5, 1), r.uniform(-.2, .5), r.normal(0, .6)]); d /= np.linalg.norm(d)
        pts = [base]; p_ = base.copy(); dd = d.copy()
        for k in range(6):
            dd = dd+r.normal(0, .55, 3); dd /= np.linalg.norm(dd); p_ = p_+dd*ln/6; pts.append(p_.copy())
        strands.append(np.array(pts)); radii.append(np.linspace(0.0011, 0.0002, 7))
    hc = bpy.data.hair_curves.new(f'down{seed}'); hc.add_curves([len(q) for q in strands])
    hc.attributes['position'].data.foreach_set('vector', np.concatenate(strands).astype(np.float32).ravel())
    if 'radius' not in hc.attributes: hc.attributes.new('radius', 'FLOAT', 'POINT')
    hc.attributes['radius'].data.foreach_set('value', np.concatenate(radii).astype(np.float32))
    hc.materials.append(DMAT)
    faces = [(j*(gx+1)+i, j*(gx+1)+i+1, (j+1)*(gx+1)+i+1, (j+1)*(gx+1)+i) for j in range(gy) for i in range(gx) if keep[j, i]]
    me = bpy.data.meshes.new(f'img{seed}'); me.from_pydata(verts, [], faces); me.update()
    uvl = me.uv_layers.new(); 
    for poly in me.polygons:
        for li in poly.loop_indices: uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    for poly in me.polygons: poly.use_smooth = True
    m = bpy.data.materials.new(f'imgmat{seed}'); m.use_nodes = True; nt = m.node_tree; N_ = nt.nodes; Lk = nt.links
    for n in list(N_): N_.remove(n)
    o = N_.new('ShaderNodeOutputMaterial'); tx = N_.new('ShaderNodeTexImage'); tx.image = img; tx.interpolation = 'Cubic'
    # satin feather: principled (sheen + anisotropic spec along the rachis + thin coat) mixed with translucency for the moon backlight
    pb = N_.new('ShaderNodeBsdfPrincipled'); tr = N_.new('ShaderNodeBsdfTranslucent')
    pb.inputs['Roughness'].default_value = float(os.environ.get('ROUGH', .28)); pb.inputs['Specular IOR Level'].default_value = float(os.environ.get('SPEC', .9))
    pb.inputs['Anisotropic'].default_value = .55; pb.inputs['Sheen Weight'].default_value = float(os.environ.get('SHEEN', .8)); pb.inputs['Sheen Roughness'].default_value = .35
    pb.inputs['Coat Weight'].default_value = float(os.environ.get('COAT', .25)); pb.inputs['Coat Roughness'].default_value = .12
    tg = N_.new('ShaderNodeTangent'); tg.direction_type = 'UV_MAP'; tg.uv_map = me.uv_layers[0].name
    m1 = N_.new('ShaderNodeMixShader'); m1.inputs[0].default_value = float(os.environ.get('TRANS', .3))
    tp = N_.new('ShaderNodeBsdfTransparent'); m3 = N_.new('ShaderNodeMixShader')
    _bm = N_.new('ShaderNodeMixRGB'); _bm.blend_type = 'MULTIPLY'; _bm.inputs[0].default_value = 1; _bm.inputs[2].default_value = (*(float(os.environ.get('BASE', .8)),)*3, 1)
    Lk.new(tx.outputs['Color'], _bm.inputs[1]); Lk.new(_bm.outputs[0], pb.inputs['Base Color']); Lk.new(tx.outputs['Color'], tr.inputs[0]); Lk.new(tg.outputs[0], pb.inputs['Tangent'])
    Lk.new(pb.outputs[0], m1.inputs[1]); Lk.new(tr.outputs[0], m1.inputs[2])
    Lk.new(tx.outputs['Alpha'], m3.inputs[0]); Lk.new(tp.outputs[0], m3.inputs[1]); Lk.new(m1.outputs[0], m3.inputs[2]); Lk.new(m3.outputs[0], o.inputs[0])
    me.materials.append(m); return (me, rme, hc)

if os.environ.get('MODE', 'A') == 'B':
    import glob as _g
    TP = sorted(_g.glob(os.path.join(os.environ.get('TEX', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tex')), '*.png'))) or sorted(_g.glob('/mnt/project-files/baram_stage_ref/feather_test/tex/*.png'))
    VAR = [image_feather(TP[v % len(TP)], 200+v) for v in range(NV)]
else:
    VAR = [make_curves(f'feather{v}', *feather_curves(100+v)) for v in range(NV)]

def rotm(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])@np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])@np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])

P = []
for i in range(N):
    z = float(os.environ.get('Z0', 6.0))+float(os.environ.get('ZR', 14.0))*rng.random()
    P.append(dict(z=z, v=int(rng.integers(NV)), len=rng.uniform(0.5, 0.85),
        k=1 if z > 15 else int(rng.choice([1, 2], p=[.6, .4])), q=int(rng.integers(5, 10)),
        x0=((i*0.6180339887) % 1)*2-1+rng.uniform(-.03, .03), y0=rng.random(), ph=rng.uniform(0, 6.283),
        amp=rng.uniform(.35, .8), roll=np.radians(rng.uniform(26, 44)), pitch=np.radians(rng.uniform(-12, 12)),
        yaw0=rng.uniform(0, 6.283), yawn=int(rng.choice([-1, 0, 0, 1])), tumble=int(rng.choice([0, 0, 0, 1, -1])),
        mirror=bool(rng.random() < .5)))
    _r2 = np.random.default_rng(500+i); P[-1].update(q2=int(_r2.integers(4, 8)), amp2=_r2.uniform(1.3, 2.3), roll2=np.radians(_r2.uniform(30, 48)), zs=_r2.uniform(3.5, 8.0), ez=_r2.uniform(1.3, 2.0), k3=int(_r2.choice([1, 1, 1, 2])), sx=_r2.choice([-1, 1])*_r2.uniform(.45, 1.05), sy=_r2.uniform(-.85, .55), _sc=1.0, y3=(i*0.618034+_r2.uniform(-.04, .04)) % 1.0, ee=1.9)
    if os.environ.get('HERO') and i % 3 != 2:
        hj = i-i//3                                   # hero index 0..7, phases evenly spaced
        P[-1].update(zs=_r2.uniform(float(os.environ.get('HZ0', 4.5)), float(os.environ.get('HZ1', 6.0))), ee=2.6, len=_r2.uniform(.6, .8), k3=1,
                     y3=(hj/float(os.environ.get('NH', 8))+_r2.uniform(-.02, .02)) % 1.0, sy=_r2.uniform(-.9, .2), sx=_r2.choice([-1, 1])*_r2.uniform(.6, 1.0), amp2=_r2.uniform(.5, .9), ez=float(os.environ.get('HEZ', 4.0)))

def state(p, t):   # MOTION 2 = falling-leaf glide: wide side swings, descent stalls at the turns and is fastest mid-swing,
    # tilt follows the swing (max at the turns), shared slow gust; MOTION 1 = old v49 physics
    if os.environ.get('MOTION', '1') == '3':   # carried by the air toward the door light: near camera -> far door, glide sway shrinking with distance
        u = (p['y3']+p['k3']*t/L) % 1.0
        zn, zf = p['zs'], 55.0
        z = zn+(zf-zn)*u**p['ez']
        q = p['q2']; w = 2*np.pi*q*t/L+p['ph']; sw = np.sin(w)
        hwn = (W/2)/F*zn; hhn = (H/2)/F*zn
        xs, ys = p['sx']*hwn, p['sy']*hhn
        dx, dy = 0.0, (300*H/480-H/2)/F*zf                     # door centre in world at depth zf
        e = u**p['ee']                                         # stays out in the open longer, then is drawn into the light
        x = xs+(dx-xs)*e+p['amp2']*p['len']*sw*(1-u)**.7
        y = ys+(dy-ys)*e+.25*p['len']*np.sin(2*w)*(1-u)
        R = rotm(p['pitch']+.15*np.sin(w+.7), p['roll2']*np.sin(w-.35), p['yaw0']+.25*np.sin(w+1.3))
        p['_sc'] = min(1, u/.06)*np.clip((1-u)/float(os.environ.get('FADE', .2)), 0, 1)**.6
        c = np.array([x, y, z]); vd = c/np.linalg.norm(c)
        ax = np.cross([0, 0, 1.0], vd); sn = np.linalg.norm(ax); cs = vd[2]
        if sn > 1e-9:
            k = ax/sn; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); R = (np.eye(3)+sn*K+(1-cs)*K@K)@R
        return c, R
    if os.environ.get('MOTION', '1') == '2':
        q = p['q2']; w = 2*np.pi*q*t/L+p['ph']; sw = np.sin(w)
        hw = (W/2)/F*p['z']; hh = (H/2)/F*p['z']; span = 2*hh+2.2*p['len']
        y = (p['y0']*span+p['k']*span*t/L+0.9*p['k']*span*np.sin(2*w)/(4*np.pi*q)) % span-hh-1.1*p['len']
        gust = .35*np.sin(2*np.pi*t/L+.8)+.12*np.sin(2*np.pi*2*t/L+2.1)
        x = p['x0']*(hw+.3)+p['amp2']*p['len']*sw+gust*(p['z']/8)
        R = rotm(p['pitch']+.15*np.sin(w+.7), p['roll2']*np.sin(w-.35), p['yaw0']+2*np.pi*p['yawn']*t/L+.25*np.sin(w+1.3))
    else:
        w = 2*np.pi*p['q']*t/L+p['ph']; sw = np.sin(w)
        hw = (W/2)/F*p['z']; hh = (H/2)/F*p['z']; span = 2*hh+2.2*p['len']
        y = (p['y0']*span+p['k']*span*t/L-0.15*span/(2*np.pi*p['q'])*np.sin(2*w)) % span-hh-1.1*p['len']
        x = p['x0']*(hw+.3)+p['amp']*p['len']*sw
        R = rotm(p['pitch']+.2*np.sin(w+.7), p['roll']*np.cos(w), p['yaw0']+2*np.pi*p['yawn']*t/L+.35*np.sin(w+1.3))
    c = np.array([x, y, p['z']]); vd = c/np.linalg.norm(c)        # face the camera ray, so tilt = rock only
    ax = np.cross([0, 0, 1.0], vd); sn = np.linalg.norm(ax); cs = vd[2]
    if sn > 1e-9:
        k = ax/sn; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); R = (np.eye(3)+sn*K+(1-cs)*K@K)@R
    return c, R
C = np.diag([1, -1, -1.0])                           # screen coords -> blender camera space

objs = []
for i, p in enumerate(P):
    o = bpy.data.objects.new(f'F{i}', None); sc.collection.objects.link(o); objs.append(o)
    for k, db in enumerate(VAR[p['v']]):
        ch = bpy.data.objects.new(f'F{i}_{k}', db); sc.collection.objects.link(ch); ch.parent = o

def place(fr):
    t = (fr % NF)/FPS
    for o, p in zip(objs, P):
        c, R = state(p, t)
        s = p['len']*p.get('_sc', 1.0)*(np.diag([-1, 1, 1]) if p['mirror'] else np.eye(3))
        M3 = C@R@s
        M = Matrix([[*M3[0], (C@c)[0]], [*M3[1], (C@c)[1]], [*M3[2], (C@c)[2]], [0, 0, 0, 1]])
        o.matrix_world = M

if __name__ == '__main__':
    out = sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else sys.argv[1]
    frames = sys.argv[-1]
    os.makedirs(out, exist_ok=True)
    idx = range(NF) if frames == 'all' else [int(v) for v in frames.split(',')]
    for fr in idx:
        # motion blur: keyframe previous/current/next transforms
        for f2 in (fr-1, fr, fr+1):
            place(f2); 
            for o in objs: o.keyframe_insert('location', frame=f2+10000); o.keyframe_insert('rotation_euler', frame=f2+10000); o.keyframe_insert('scale', frame=f2+10000)
        sc.frame_set(fr+10000)
        sc.render.filepath = f'{out}/f_{fr:04d}.png'
        bpy.ops.render.render(write_still=True)

# 하늘을 달리다 chorus test - Blender base layers (clouds / road / streaks)
# blender -b -P haneul_bl.py -- OUTDIR [W H NF ENGINE LAYERS FRAMES]
import bpy, math, random, sys, os, json
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = argv[0] if len(argv) > 0 else '/tmp/haneul_out'
W = int(argv[1]) if len(argv) > 1 else 2640
H = int(argv[2]) if len(argv) > 2 else 960
NF = int(argv[3]) if len(argv) > 3 else 360
ENGINE = argv[4] if len(argv) > 4 else 'EEVEE'
LAYERS = (argv[5] if len(argv) > 5 else 'clouds,road,streaks').split(',')
FRAMES = argv[6] if len(argv) > 6 else 'all'      # 'all' or comma list for stills
os.makedirs(OUT, exist_ok=True)

L = 90.0            # tile length (m); camera travels exactly L per loop -> seamless
KMIN, KMAX = -1, 7
TRAVEL = 2 * L    # camera travel per loop (multiple of L)  # tiles instanced
CAM_Z = 7.0
SKY_HOR = (0.61, 0.78, 1.0)   # haze colour = sky near horizon (sRGB-ish, linearised below)
def lin(c): return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)

# ---------------- reset
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
sc.render.fps = 60
sc.frame_start, sc.frame_end = 0, NF - 1
sc.render.film_transparent = True
sc.view_settings.view_transform = 'Standard'
sc.view_settings.look = 'None'
if ENGINE == 'EEVEE':
    for e in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        try:
            sc.render.engine = e; break
        except Exception:
            pass
    try:
        sc.eevee.taa_render_samples = 32
    except Exception:
        pass
else:
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 24
    sc.cycles.device = os.environ.get('CYC_DEVICE', 'CPU')
    if sc.cycles.device == 'GPU':
        cp = bpy.context.preferences.addons['cycles'].preferences
        for t in ('OPTIX', 'CUDA'):
            try:
                cp.compute_device_type = t; cp.get_devices()
                if any(d.type == t for d in cp.devices): break
            except Exception:
                pass
        for d in cp.devices: d.use = (d.type != 'CPU')
        print('GPU', cp.compute_device_type, [d.name for d in cp.devices if d.use])
    sc.cycles.samples = int(os.environ.get('CYC_SAMPLES', '24'))
    sc.cycles.transparent_max_bounces = 128
    sc.cycles.max_bounces = 128
sc.render.use_motion_blur = True
try:
    sc.render.motion_blur_shutter = 0.6
except Exception:
    pass

world = bpy.data.worlds.new('W'); sc.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
bg.inputs[0].default_value = (*lin((0.70, 0.82, 1.0)), 1)
bg.inputs[1].default_value = 1.0

rnd = random.Random(7)

# ---------------- materials
def cloud_mat():
    m = bpy.data.materials.new('cloud'); m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; Lk = nt.links
    for n in list(N): N.remove(n)
    out = N.new('ShaderNodeOutputMaterial')
    dif = N.new('ShaderNodeBsdfDiffuse'); dif.inputs[0].default_value = (1, 1, 1, 1)
    em = N.new('ShaderNodeEmission')
    if False:
        s2r = N.new('ShaderNodeShaderToRGB'); Lk.new(dif.outputs[0], s2r.inputs[0])
        lum = s2r.outputs[0]
    else:
        lum = None
    ramp = N.new('ShaderNodeValToRGB')
    cr = ramp.color_ramp; cr.interpolation = 'EASE'
    cr.elements[0].position = 0.0; cr.elements[0].color = (*lin((0.60, 0.68, 0.94)), 1)   # soft periwinkle shadow
    cr.elements[1].position = 0.75; cr.elements[1].color = (*lin((1.0, 1.0, 1.0)), 1)
    e = cr.elements.new(0.32); e.color = (*lin((0.78, 0.84, 0.99)), 1)
    if lum is not None:
        bw = N.new('ShaderNodeRGBToBW'); Lk.new(lum, bw.inputs[0]); Lk.new(bw.outputs[0], ramp.inputs[0])
    else:
        lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = 0.35
        inv = N.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1.0
        Lk.new(lw.outputs['Facing'], inv.inputs[1])
        tcg = N.new('ShaderNodeTexCoord'); sz = N.new('ShaderNodeSeparateXYZ'); Lk.new(tcg.outputs['Generated'], sz.inputs[0])
        hm = N.new('ShaderNodeMix'); hm.data_type = 'FLOAT'; hm.inputs[0].default_value = 0.55
        Lk.new(inv.outputs[0], hm.inputs[2]); Lk.new(sz.outputs['Z'], hm.inputs[3])
        Lk.new(hm.outputs[0], ramp.inputs[0])
    # warm rim (backlight from the light source ahead)
    fr = N.new('ShaderNodeLayerWeight'); fr.inputs[0].default_value = 0.25
    rim = N.new('ShaderNodeMix'); rim.data_type = 'RGBA'; rim.blend_type = 'SCREEN'
    rim.inputs[7].default_value = (*lin((1.0, 0.93, 0.80)), 1)
    rp = N.new('ShaderNodeMath'); rp.operation = 'POWER'; rp.inputs[1].default_value = 2.0
    Lk.new(fr.outputs['Fresnel'], rp.inputs[0])
    rk = N.new('ShaderNodeMath'); rk.operation = 'MULTIPLY'; rk.inputs[1].default_value = 0.0
    Lk.new(rp.outputs[0], rk.inputs[0]); Lk.new(rk.outputs[0], rim.inputs[0])
    Lk.new(ramp.outputs[0], rim.inputs[6])
    # haze toward horizon colour by distance
    cam = N.new('ShaderNodeCameraData')
    mr = N.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 25; mr.inputs['From Max'].default_value = 260
    Lk.new(cam.outputs['View Distance'], mr.inputs['Value'])
    hz = N.new('ShaderNodeMix'); hz.data_type = 'RGBA'
    hz.inputs[7].default_value = (*lin(SKY_HOR), 1)
    Lk.new(mr.outputs[0], hz.inputs[0]); Lk.new(rim.outputs[2], hz.inputs[6])
    Lk.new(hz.outputs[2], em.inputs[0])
    # fade out at far distance + near camera (avoid popping)
    mf = N.new('ShaderNodeMapRange'); mf.inputs['From Min'].default_value = 330; mf.inputs['From Max'].default_value = 420
    Lk.new(cam.outputs['View Distance'], mf.inputs['Value'])
    mn = N.new('ShaderNodeMapRange'); mn.inputs['From Min'].default_value = 9; mn.inputs['From Max'].default_value = 3
    Lk.new(cam.outputs['View Distance'], mn.inputs['Value'])
    mx0 = N.new('ShaderNodeMath'); mx0.operation = 'MAXIMUM'
    Lk.new(mf.outputs[0], mx0.inputs[0]); Lk.new(mn.outputs[0], mx0.inputs[1])
    lw2 = N.new('ShaderNodeLayerWeight'); lw2.inputs[0].default_value = 0.35
    ea = N.new('ShaderNodeMapRange'); ea.inputs['From Min'].default_value = 0.55; ea.inputs['From Max'].default_value = 0.97
    ea.interpolation_type = 'SMOOTHSTEP'
    Lk.new(lw2.outputs['Facing'], ea.inputs['Value'])
    mx = N.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'
    Lk.new(mx0.outputs[0], mx.inputs[0]); Lk.new(ea.outputs[0], mx.inputs[1])
    tr = N.new('ShaderNodeBsdfTransparent'); mix = N.new('ShaderNodeMixShader')
    Lk.new(mx.outputs[0], mix.inputs[0]); Lk.new(em.outputs[0], mix.inputs[1]); Lk.new(tr.outputs[0], mix.inputs[2])
    Lk.new(mix.outputs[0], out.inputs[0])
    try:
        m.surface_render_method = 'DITHERED'
    except Exception:
        pass
    return m

def emit_mat(name, rgb=None, strength=4.0, rainbow=False):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; N = nt.nodes; Lk = nt.links
    for n in list(N): N.remove(n)
    out = N.new('ShaderNodeOutputMaterial'); em = N.new('ShaderNodeEmission')
    em.inputs[1].default_value = strength
    if rainbow:
        tc = N.new('ShaderNodeTexCoord'); sep = N.new('ShaderNodeSeparateXYZ')
        Lk.new(tc.outputs['UV'], sep.inputs[0])
        ramp = N.new('ShaderNodeValToRGB'); cr = ramp.color_ramp; cr.interpolation = 'LINEAR'
        cols = [(1.0, 0.25, 0.35), (1.0, 0.55, 0.2), (1.0, 0.92, 0.3), (0.35, 1.0, 0.45), (0.25, 0.75, 1.0), (0.35, 0.35, 1.0), (0.75, 0.35, 1.0)]
        cr.elements[0].position = 0.0; cr.elements[0].color = (*lin(cols[0]), 1)
        cr.elements[1].position = 1.0; cr.elements[1].color = (*lin(cols[-1]), 1)
        for i, c in enumerate(cols[1:-1], 1):
            e = cr.elements.new(i / (len(cols) - 1)); e.color = (*lin(c), 1)
        Lk.new(sep.outputs['X'], ramp.inputs[0])
        # light pulses running along the road (world-anchored, period L/6 -> loops)
        wpos = N.new('ShaderNodeSeparateXYZ'); Lk.new(tc.outputs['Object'], wpos.inputs[0])
        k = N.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = 6.0 / L * 2 * math.pi
        Lk.new(wpos.outputs['Y'], k.inputs[0])
        sn = N.new('ShaderNodeMath'); sn.operation = 'SINE'; Lk.new(k.outputs[0], sn.inputs[0])
        a = N.new('ShaderNodeMath'); a.operation = 'MULTIPLY_ADD'; a.inputs[1].default_value = 0.35; a.inputs[2].default_value = 1.0
        Lk.new(sn.outputs[0], a.inputs[0])
        # soft side edges
        ed = N.new('ShaderNodeMath'); ed.operation = 'PINGPONG'; ed.inputs[1].default_value = 0.5
        Lk.new(sep.outputs['X'], ed.inputs[0])
        es = N.new('ShaderNodeMapRange'); es.inputs['From Min'].default_value = 0.0; es.inputs['From Max'].default_value = 0.12
        Lk.new(ed.outputs[0], es.inputs['Value'])
        st = N.new('ShaderNodeMath'); st.operation = 'MULTIPLY'; Lk.new(a.outputs[0], st.inputs[0]); Lk.new(es.outputs[0], st.inputs[1])
        cam = N.new('ShaderNodeCameraData')
        nf = N.new('ShaderNodeMapRange'); nf.inputs['From Min'].default_value = 4; nf.inputs['From Max'].default_value = 40
        nf.inputs['To Min'].default_value = 0.15; nf.inputs['To Max'].default_value = 1.0
        Lk.new(cam.outputs['View Distance'], nf.inputs['Value'])
        st3 = N.new('ShaderNodeMath'); st3.operation = 'MULTIPLY'; Lk.new(st.outputs[0], st3.inputs[0]); Lk.new(nf.outputs[0], st3.inputs[1])
        st2 = N.new('ShaderNodeMath'); st2.operation = 'MULTIPLY'; st2.inputs[1].default_value = strength
        Lk.new(a.outputs[0], st2.inputs[0]); Lk.new(st2.outputs[0], em.inputs[1])
        trp = N.new('ShaderNodeBsdfTransparent'); mxs = N.new('ShaderNodeMixShader')
        Lk.new(st3.outputs[0], mxs.inputs[0]); Lk.new(trp.outputs[0], mxs.inputs[1]); Lk.new(em.outputs[0], mxs.inputs[2])
        m['_road_mix'] = 1
        pas = N.new('ShaderNodeMix'); pas.data_type = 'RGBA'; pas.inputs[0].default_value = 0.3
        pas.inputs[7].default_value = (1, 1, 1, 1); Lk.new(ramp.outputs[0], pas.inputs[6])
        Lk.new(pas.outputs[2], em.inputs[0])
    else:
        em.inputs[0].default_value = (*lin(rgb), 1)
    if rainbow:
        Lk.new(mxs.outputs[0], out.inputs[0])
    else:
        Lk.new(em.outputs[0], out.inputs[0])
    return m

M_CLOUD = cloud_mat()
M_ROAD = emit_mat('road', rainbow=True, strength=1.0)
M_STREAK = emit_mat('streak', rgb=(1.0, 0.98, 0.94), strength=6.0)
M_SPARK = emit_mat('spark', rgb=(0.92, 0.96, 1.0), strength=8.0)

def coll(name):
    c = bpy.data.collections.new(name); sc.collection.children.link(c); return c

# ---------------- clouds (one tile, instanced)
tile = bpy.data.collections.new('cloud_tile')   # not linked to scene; instanced
def blob(cx, cy, cz, size, n):
    parts = []
    n = max(5, n // 2)
    for i in range(n):
        r = size * rnd.uniform(0.45, 0.80)
        ox = rnd.uniform(-1.1, 1.1) * size; oy = rnd.uniform(-1.3, 1.3) * size; oz = rnd.uniform(-0.15, 0.45) * size * (1 - abs(ox) / (1.3 * size))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=r, location=(cx + ox, cy + oy, cz + oz + r * 0.3))
        o = bpy.context.active_object; o.scale.z = rnd.uniform(0.75, 0.95); parts.append(o)
        # cauliflower sub-puffs on the upper half of each puff
        for j in range(rnd.randint(3, 6)):
            th = rnd.uniform(0, 2 * math.pi); ph = rnd.uniform(0.2, 1.2)
            rr = r * rnd.uniform(0.32, 0.5)
            px = cx + ox + math.cos(th) * math.cos(ph) * r * 0.85
            py = cy + oy + math.sin(th) * math.cos(ph) * r * 0.85
            pz = cz + oz + r * 0.3 + math.sin(ph) * r * 0.8
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=rr, location=(px, py, pz))
            parts.append(bpy.context.active_object)
    # flat-ish bottom puff row
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    o = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    rm = o.modifiers.new('rm', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = max(0.3, size * 0.10)
    bpy.ops.object.modifier_apply(modifier='rm')
    tx = bpy.data.textures.get('billow') or bpy.data.textures.new('billow', 'CLOUDS')
    tx.noise_scale = 0.9; tx.noise_depth = 2
    rm = o.modifiers.new('rm', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = max(0.25, size * 0.07)
    sm = o.modifiers.new('sm', 'SMOOTH'); sm.factor = 0.8; sm.iterations = 8
    bpy.ops.object.modifier_apply(modifier='rm'); bpy.ops.object.modifier_apply(modifier='sm')
    # flatten the underside (cumulus base)
    zb = cz + size * 0.05
    for v in o.data.vertices:
        if v.co.z < zb: v.co.z = zb + (v.co.z - zb) * 0.25
    bpy.ops.object.shade_smooth()
    o.data.materials.append(M_CLOUD)
    for c in o.users_collection: c.objects.unlink(o)
    tile.objects.link(o)
    # origin to blob base centre so breathing grows upward
    o.data.transform(__import__('mathutils').Matrix.Translation((-cx, -cy, -cz)))
    o.location = (cx, cy, cz)
    k = rnd.choice((1, 2)); ph = rnd.uniform(0, 1); amp = rnd.uniform(0.03, 0.07)
    for f in range(0, NF + 1, 12):
        s_ = 1 + amp * math.sin(2 * math.pi * (k * f / NF + ph))
        o.scale = (1 + (s_ - 1) * 0.6, 1 + (s_ - 1) * 0.6, s_)
        o.keyframe_insert('scale', frame=f)
    return o

# layout per tile: y in [0, L)
def place_tile():
    # cloud floor both sides of the road, low (below eye line)
    for i in range(10):
        side = -1 if i % 2 == 0 else 1
        x = side * rnd.uniform(12, 40); y = rnd.uniform(0, L); z = rnd.uniform(-9, -4)
        blob(x, y, z, rnd.uniform(5.0, 8.0), rnd.randint(9, 14))
    # side walls further out, tops just above eye line
    for i in range(6):
        side = -1 if i % 2 == 0 else 1
        x = side * rnd.uniform(40, 75); y = rnd.uniform(0, L); z = rnd.uniform(-6, 2)
        blob(x, y, z, rnd.uniform(9, 14), rnd.randint(10, 15))
    # far big banks (towering, hazy)
    for i in range(4):
        side = -1 if i % 2 == 0 else 1
        x = side * rnd.uniform(90, 150); y = rnd.uniform(0, L); z = rnd.uniform(0, 14)
        blob(x, y, z, rnd.uniform(16, 24), rnd.randint(10, 14))
    # sea of clouds far below the road
    for i in range(8):
        x = rnd.uniform(-16, 16); y = rnd.uniform(0, L); z = rnd.uniform(-22, -15)
        blob(x, y, z, rnd.uniform(6, 9), rnd.randint(8, 12))

place_tile()
C_CLOUDS = coll('clouds')
for k in range(KMIN, KMAX + 1):
    inst = bpy.data.objects.new(f'tile_{k}', None)
    inst.instance_type = 'COLLECTION'; inst.instance_collection = tile
    inst.location = (0, k * L, 0)
    C_CLOUDS.objects.link(inst)

# ---------------- rainbow road (static long strip; pulses world-anchored)
C_ROAD = coll('road')
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
road = bpy.context.active_object
road.scale = (7.0, 1.0, 1.0)
y0, y1 = -30.0, 520.0
road.data.vertices[0].co = (-0.5, y0, 0); road.data.vertices[1].co = (0.5, y0, 0)
road.data.vertices[2].co = (-0.5, y1, 0); road.data.vertices[3].co = (0.5, y1, 0)
bpy.ops.object.transform_apply(scale=True)
road.data.materials.append(M_ROAD)
for c in road.users_collection: c.objects.unlink(road)
C_ROAD.objects.link(road)

# ---------------- streaks + sparks (one tile, instanced)
stile = bpy.data.collections.new('streak_tile')
for i in range(55):
    ang = rnd.uniform(0, 2 * math.pi); rad = rnd.uniform(8, 36)
    x = math.cos(ang) * rad; z = CAM_Z + math.sin(ang) * rad * 0.7
    if z < -4: z = -4 + rnd.uniform(0, 3)
    y = rnd.uniform(0, L); ln = rnd.uniform(5, 16); r = rnd.uniform(0.015, 0.045)
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=r, depth=ln, location=(x, y, z), rotation=(math.pi / 2, 0, 0))
    o = bpy.context.active_object; o.data.materials.append(M_STREAK)
    for c in o.users_collection: c.objects.unlink(o)
    stile.objects.link(o)
for i in range(60):
    ang = rnd.uniform(0, 2 * math.pi); rad = rnd.uniform(9, 40)
    x = math.cos(ang) * rad; z = CAM_Z + math.sin(ang) * rad * 0.7
    y = rnd.uniform(0, L)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=rnd.uniform(0.04, 0.12), location=(x, y, z))
    o = bpy.context.active_object; o.data.materials.append(M_SPARK)
    for c in o.users_collection: c.objects.unlink(o)
    stile.objects.link(o)
C_STREAK = coll('streaks')
for k in range(KMIN, KMAX + 1):
    inst = bpy.data.objects.new(f'stile_{k}', None)
    inst.instance_type = 'COLLECTION'; inst.instance_collection = stile
    inst.location = (0, k * L, 0)
    C_STREAK.objects.link(inst)

# ---------------- lights
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.0
so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so)
so.rotation_euler = (math.radians(50), 0, math.radians(180))   # from behind-above the camera, lighting cloud fronts
try:
    sun.angle = math.radians(10)
except Exception:
    pass

# ---------------- camera: forward exactly L per loop, gentle periodic bob/roll
cd = bpy.data.cameras.new('cam'); cd.lens = 20; cd.clip_end = 1000; cd.sensor_width = 36
cam = bpy.data.objects.new('cam', cd); sc.collection.objects.link(cam); sc.camera = cam
PITCH = math.radians(84)    # 90 = level; slightly down
for f in range(-2, NF + 3):
    t = f / NF
    cam.location = (1.6 * math.sin(2 * math.pi * t), TRAVEL * t, CAM_Z + 0.9 * math.sin(4 * math.pi * t + 0.6))
    cam.rotation_euler = (PITCH + math.radians(0.8) * math.sin(2 * math.pi * t + 2.0), math.radians(3.0) * math.sin(2 * math.pi * t + 1.3), 0)
    cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_euler', frame=f)
for fc in (cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, 'fcurves') else []):
    for kp in fc.keyframe_points: kp.interpolation = 'LINEAR'

# vanishing point on screen (for AE light source)
from bpy_extras.object_utils import world_to_camera_view
sc.frame_set(0)
vp = world_to_camera_view(sc, cam, Vector((0, cam.location.y + 5000, CAM_Z + 5000 * math.cos(PITCH) * 0)))
vp_dir = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
far = cam.location + Vector((0, 1, 0)) * 5000
vpp = world_to_camera_view(sc, cam, far)
json.dump({'vp_x': vpp.x * W, 'vp_y': (1 - vpp.y) * H, 'L': L, 'NF': NF}, open(os.path.join(OUT, 'vp.json'), 'w'))
print('VP', vpp.x * W, (1 - vpp.y) * H)

# ---------------- render per layer
def only(c):
    vl = sc.view_layers[0]
    for cc in (C_CLOUDS, C_ROAD, C_STREAK):
        lc = vl.layer_collection.children[cc.name]
        if cc is c:
            lc.exclude = False; lc.holdout = False
        elif cc is C_CLOUDS:
            lc.exclude = False; lc.holdout = True   # clouds occlude light layers
        else:
            lc.exclude = True

LAY = {'clouds': C_CLOUDS, 'road': C_ROAD, 'streaks': C_STREAK}
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGBA'
sc.render.image_settings.color_depth = '16'
for name in LAYERS:
    if name == 'all':
        for lc in sc.view_layers[0].layer_collection.children: lc.exclude = False; lc.holdout = False
    else:
        only(LAY[name])
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    if FRAMES == 'all':
        sc.render.filepath = os.path.join(d, 'f_')
        bpy.ops.render.render(animation=True)
    else:
        for f in [int(x) for x in FRAMES.split(',')]:
            sc.frame_set(f)
            sc.render.filepath = os.path.join(d, f'f_{f:04d}.png')
            bpy.ops.render.render(write_still=True)
print('DONE')

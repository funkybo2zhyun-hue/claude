"""Blender 5.0 (Cycles): the near floating bokeh for H5 v3 (재현 12/9 "원래 있던 보케도 덧씌워서, 지금 있는 기능으로 새로").
Real light motes hang 0.45-2 m in front of the same 85 mm f/2 7-blade lens focused at 10 m, so Cycles makes true
lens bokeh discs: size from depth (near = big, soft, faint; far = smaller, brighter), blade shape from the iris.
  * cat's eye: a black front-lens rim (hole plane 6 cm in front of the iris) clips the off-axis ray bundles, so
    discs toward the frame edges turn into lemons, exactly as a real fast lens vignettes.
  * colour fringe: longitudinal chromatic aberration = each channel rendered with its own focus (R a bit farther,
    B a bit nearer); compose.py takes R/G/B from the three renders.
  * look like v22: ~28 discs, warm amber/orange + cool blue/white, slow rise and sideways drift at 1.5x the v22
    bokeh speed, each disc lives T/k seconds (k integer) with a sin^2 fade, so the motion repeats every T exactly.
usage: blender -b -P bk_near.py -- OUTDIR CHANNEL(R|G|B|W) F_START F_END SPP T0"""
import bpy, sys, math, os, numpy as np
a = sys.argv[sys.argv.index("--") + 1:]
OUT, CH, FS, FE, SPP, T0 = a[0], a[1], int(a[2]), int(a[3]), int(a[4]), float(a[5])
RW, RH = 1320, 480; FOC = 85.0; SW = 36.0; SH = SW * RH / RW; FSTOP = 2.0
DF = {"R": 10.25, "G": 10.0, "B": 9.78, "W": 10.0}[CH]        # per-channel focus -> R disc a touch bigger than B
FPS = 30; T = 1904 / 30
RHO = float(os.environ.get("RHO", "0.12")); DEN = os.environ.get("DEN", "0") == "1"
PX = SW / RW                                                     # mm per output pixel

sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)

# ---------------- camera (static: the motes drift on their own; the far city keeps its own sway)
cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.lens = FOC; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = SW; cd.clip_start = 0.01; cd.clip_end = 100
cd.dof.use_dof = True; cd.dof.focus_distance = DF; cd.dof.aperture_fstop = FSTOP * 0.92   # sampled pupil a bit wider than the iris plate
cd.dof.aperture_blades = 0; cd.dof.aperture_rotation = 0.31   # iris shape comes from the plate below; cd.dof.aperture_ratio = 1.0

# ---------------- front-lens rim for the cat's eye: black plane with a round hole, 6 cm in front of the iris
APER = FOC / FSTOP / 1000.0                                      # iris diameter (m) = 42.5 mm
ZR = 0.06; HOLE = APER / 2 + ZR * math.tan(math.atan(SW / 2 / FOC)) * 0.62   # clips the outer third of the field
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=HOLE, fill_type="NOTHING", location=(0, 0, -ZR))
inner = bpy.context.active_object
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=0.5, fill_type="NOTHING", location=(0, 0, -ZR))
outer = bpy.context.active_object
inner.select_set(True); outer.select_set(True); bpy.context.view_layer.objects.active = outer; bpy.ops.object.join()
rim = bpy.context.active_object; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.bridge_edge_loops(); bpy.ops.object.mode_set(mode="OBJECT")
bm = bpy.data.materials.new("black"); bm.use_nodes = True; nt = bm.node_tree; nt.nodes.clear()
mo = nt.nodes.new("ShaderNodeOutputMaterial")
bk = nt.nodes.new("ShaderNodeBsdfDiffuse"); bk.inputs[0].default_value = (0, 0, 0, 1)
nt.links.new(bk.outputs[0], mo.inputs[0]); rim.data.materials.append(bm)
# ---------------- bright disc rim: an apodising plate 12 mm in front of the iris (acts on every field position the
# same way) passes more light at the edge of the pupil than at its centre, as a real fast lens with spherical
# aberration does -> each bokeh disc has a brighter rim and a softer middle.
bpy.ops.mesh.primitive_circle_add(vertices=128, radius=APER, fill_type="NGON", location=(0, 0, -0.012))
apo = bpy.context.active_object
am = bpy.data.materials.new("apo"); am.use_nodes = True; nt = am.node_tree; nt.nodes.clear()
geo = nt.nodes.new("ShaderNodeNewGeometry"); sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(geo.outputs["Position"], sep.inputs[0])
def mth(op, a, b=None):
    n = nt.nodes.new("ShaderNodeMath"); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.links.new(v, n.inputs[i])
    return n.outputs[0]
r2 = mth("ADD", mth("MULTIPLY", sep.outputs[0], sep.outputs[0]), mth("MULTIPLY", sep.outputs[1], sep.outputs[1]))
# 7-blade iris with curved blades (f/2, rotation 0.31): edge radius between a straight heptagon and a circle
phi = mth("ARCTAN2", sep.outputs[1], sep.outputs[0])
w = mth("SUBTRACT", mth("FLOORED_MODULO", mth("SUBTRACT", phi, 0.31), 2 * math.pi / 7), math.pi / 7)
Ra = APER / 2
redge = mth("ADD", mth("MULTIPLY", mth("DIVIDE", math.cos(math.pi / 7), mth("COSINE", w)), Ra * 0.55), Ra * 0.45 * math.cos(math.pi / 7) ** 0.5)
rr = mth("SQRT", r2); q = mth("DIVIDE", rr, redge)                 # 0 centre .. 1 blade edge
inside = mth("MINIMUM", mth("MAXIMUM", mth("MULTIPLY", mth("SUBTRACT", 1.0, q), 60.0), 0.0), 1.0)
prof = mth("ADD", mth("MULTIPLY", mth("POWER", q, 8.0), 0.86), 0.14)   # 0.14 centre -> 1.0 thin bright rim (like v22)
tr = mth("MULTIPLY", prof, inside)
tb = nt.nodes.new("ShaderNodeBsdfTransparent"); comb = nt.nodes.new("ShaderNodeCombineColor")
for i in range(3): nt.links.new(tr, comb.inputs[i])
nt.links.new(comb.outputs[0], tb.inputs[0]); mo2 = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(tb.outputs[0], mo2.inputs[0])
apo.data.materials.append(am)

# ---------------- motes
rng = np.random.default_rng(31)
COLS = [(1.00, 0.53, 0.16), (1.00, 0.66, 0.31), (1.00, 0.80, 0.50), (0.45, 0.68, 1.00), (0.35, 0.55, 1.00), (0.80, 0.90, 1.00)]
CW = np.array([0.24, 0.22, 0.16, 0.16, 0.10, 0.12])               # v22 colours were mostly amber; keep it warm-led
N = 28
def coc_r(d):   # disc radius in output px for a point at d (m), focus 10 m, f/2
    return 0.5 * (FOC * FOC / (FSTOP * (10.0 * 1000 - FOC))) * abs(10.0 / d - 1) * (10.0 * 1000 - FOC) / (10.0 * 1000) / PX * 1.0
MOTES = []
for i in range(N):
    near = rng.random()
    Rt = 26 + near * 120                                         # disc radius like v22 (26..146 px): uniform
    d = 10.0 / (1 + Rt / (coc_r(5.0) / 1.0))                     # depth that gives it: 2.0 m (small) .. 0.47 m (big)
    k = int(rng.choice([2, 3, 4]))                               # lives per loop -> each life T/k (16-32 s)
    lives = []
    for j in range(k):
        R = coc_r(d)
        u0 = rng.uniform(-0.05 * RW, 1.05 * RW); v0 = rng.uniform(-0.05 * RH, 1.05 * RH)
        vy = -rng.uniform(4, 18) * (0.6 + near) * 0.225; vx = rng.uniform(-7, 7) * 0.225      # px/s = v22 (already x1.5) x1.5
        c = np.array(COLS[int(rng.choice(len(COLS), p=CW / CW.sum()))]) * rng.uniform(0.9, 1.05)
        lives.append((u0, v0, vx, vy, c))
    lum = (0.060 - 0.035 * near) * rng.uniform(0.8, 1.2)        # target disc value (linear): near = fainter
    MOTES.append(dict(d=d, k=k, ph=float(rng.uniform(0, 1)), lives=lives, lum=lum))

def place(u, v, d):
    return ((u / RW - 0.5) * SW / FOC * d, -(v / RH - 0.5) * SH / FOC * d, -d)

objs = []
for m in MOTES:
    R = coc_r(m["d"])
    rs = RHO * R * PX / FOC * m["d"]                            # mote radius (m): in-focus image = RHO of the disc
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=rs, location=(0, 0, -m["d"]))
    ob = bpy.context.active_object
    mat = bpy.data.materials.new("e"); mat.use_nodes = True; t = mat.node_tree; t.nodes.clear()
    em = t.nodes.new("ShaderNodeEmission"); oo = t.nodes.new("ShaderNodeOutputMaterial")
    tp = t.nodes.new("ShaderNodeBsdfTransparent"); ad = t.nodes.new("ShaderNodeAddShader")   # see-through: a near mote
    t.links.new(em.outputs[0], ad.inputs[0]); t.links.new(tp.outputs[0], ad.inputs[1]); t.links.new(ad.outputs[0], oo.inputs[0])  # never shadows a far one
    ob.data.materials.append(mat)
    rho = rs * FOC / m["d"] / PX
    m["S"] = m["lum"] * (R + rho) ** 2 / rho ** 2                # same energy spread over the disc
    m["ob"] = ob; m["em"] = em
for f in range(FS, FE + 1):
    t = T0 + (f - 1) / FPS
    for m in MOTES:
        L = T / m["k"]; u = t / L + m["ph"]; j = int(math.floor(u)) % m["k"]; fr = u - math.floor(u)
        u0, v0, vx, vy, c = m["lives"][j]
        env = math.sin(math.pi * fr) ** 2
        age = (fr - 0.5) * L
        m["ob"].location = place(u0 + vx * age, v0 + vy * age, m["d"]); m["ob"].keyframe_insert("location", frame=f)
        cc = c if CH == "W" else c
        m["em"].inputs[0].default_value = (cc[0], cc[1], cc[2], 1); m["em"].inputs[0].keyframe_insert("default_value", frame=f)
        m["em"].inputs[1].default_value = m["S"] * env; m["em"].inputs[1].keyframe_insert("default_value", frame=f)

sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dt in ("OPTIX", "CUDA", "METAL"):
    try:
        prefs.compute_device_type = dt; prefs.get_devices(); break
    except Exception: pass
for dv in prefs.devices: dv.use = dv.type != "CPU"
sc.cycles.device = "GPU"; sc.cycles.samples = SPP; sc.cycles.use_adaptive_sampling = False; sc.cycles.use_denoising = DEN
sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 8; sc.cycles.seed = 0; sc.cycles.use_animated_seed = True; sc.cycles.filter_width = 1.0
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0, 0, 0); sc.world.use_nodes = True
for n in sc.world.node_tree.nodes:
    if n.type == "BACKGROUND": n.inputs[0].default_value = (0, 0, 0, 1); n.inputs[1].default_value = 0.0
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.resolution_x = RW; sc.render.resolution_y = RH; sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "HDR"; sc.render.fps = FPS; sc.frame_start = FS; sc.frame_end = FE
sc.render.filepath = os.path.join(OUT, f"{CH}_####")
print("motes", [(round(m["d"], 2), round(coc_r(m["d"]))) for m in MOTES], flush=True)
bpy.ops.render.render(animation=True)
print("RENDER DONE", flush=True)

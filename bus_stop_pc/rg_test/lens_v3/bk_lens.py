"""Blender 5.0 (Cycles) real lens for H5: the background is a depth mesh built so that every plate pixel sits on its
own camera ray at its own distance (sky/skyline/bridge 2 km, river as a real water plane from the far bank ~90 m to
12 m behind the fence, rail and below at the focus distance). An 85 mm lens focused at 10 m (the bus stop) with a
7-blade iris then makes the bokeh physically: every light piece becomes a blade-shaped disc whose size follows its
depth, colour and brightness come from the light itself, discs overlap and cat-eye nothing (no vignetting faked).
Slow drift = the camera sways 2-3 cm sideways while staying aimed at the focus plane, so the far city slides a few
pixels behind the sharp bus stop (true parallax; near water slides less than the skyline).
usage: blender -b -P bk_lens.py -- BGDIR OUTDIR FSTOP F_START F_END SAMPLES DRIFT(0/1) T0"""
import bpy, sys, math, os, numpy as np
a = sys.argv[sys.argv.index("--") + 1:]
BG, OUT, FSTOP, FS, FE, SPP, DRIFT, T0 = a[0], a[1], float(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]), float(a[7])
PW, PH = 1808, 656; RW, RH = 1320, 480; FOC = 85.0; SW = 36.0; SH = SW * RH / RW
DF = 10.0; FPS = 30; T = 1904 / 30

def depth(v):
    if v < 397: return 2000.0
    return max(816.0 / (v - 388.0), DF) if v < 455 else DF

sc = bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
STEP = 2; MX, MY = 48, 24
us = np.arange(-MX, PW + MX + 1, STEP, dtype=np.float64); vs = np.arange(-MY, PH + MY + 1, STEP, dtype=np.float64)
# make sure the bank line and the rail are mesh rows (depth steps sit on an edge)
vs = np.unique(np.concatenate([vs, [396.5, 397.0, 454.5, 455.0]]))
nu, nv = len(us), len(vs)
U, V = np.meshgrid(us, vs)
D = np.vectorize(depth)(V)
X = (U / PW - 0.5) * SW / FOC * D; Y = -(V / PH - 0.5) * SH / FOC * D; Z = -D
verts = np.stack([X, Y, Z], -1).reshape(-1, 3)
idx = np.arange(nu * nv).reshape(nv, nu)
q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
me = bpy.data.meshes.new("bg"); me.from_pydata(verts.tolist(), [], q.tolist()); me.update()
uv = me.uv_layers.new(name="UV")
uvv = np.stack([U / PW, 1 - V / PH], -1).reshape(-1, 2)
loops = q.reshape(-1)
uv.data.foreach_set("uv", uvv[loops].reshape(-1))
ob = bpy.data.objects.new("bg", me); sc.collection.objects.link(ob)
mat = bpy.data.materials.new("bgmat"); mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
tex = nt.nodes.new("ShaderNodeTexImage"); em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
img = bpy.data.images.load(os.path.join(BG, sorted(f for f in os.listdir(BG) if f.startswith("b_"))[0])); img.source = "SEQUENCE"; img.colorspace_settings.name = "Linear Rec.709"
tex.image = img; tex.interpolation = "Linear"; tex.extension = "EXTEND"
tex.image_user.frame_duration = 100000; tex.image_user.frame_start = 1; tex.image_user.frame_offset = -1; tex.image_user.use_auto_refresh = True
nt.links.new(tex.outputs[0], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0]); em.inputs[1].default_value = 1.0
me.materials.append(mat)
cd = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
cd.lens = FOC; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = SW; cd.clip_start = 0.05; cd.clip_end = 10000
cd.dof.use_dof = True; cd.dof.focus_distance = DF; cd.dof.aperture_fstop = FSTOP; cd.dof.aperture_blades = 7; cd.dof.aperture_rotation = 0.31; cd.dof.aperture_ratio = 1.0
cam.rotation_mode = "XYZ"
for f in range(FS, FE + 1):
    t = T0 + (f - 1) / FPS
    tx = 0.024 * math.sin(2 * math.pi * 8 * t / T) if DRIFT else 0.0           # 8 sways per loop (~7.9 s), ~7 px at the skyline
    ty = 0.007 * math.sin(2 * math.pi * 6 * t / T + 1.1) if DRIFT else 0.0
    cam.location = (tx, ty, 0.0)
    cam.rotation_euler = (math.atan2(-ty, DF), math.atan2(tx, DF), 0.0)      # stay aimed at the focus plane
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
for fc in (cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []):
    for k in fc.keyframe_points: k.interpolation = "LINEAR"
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for dt in ("OPTIX", "CUDA", "METAL"):
    try:
        prefs.compute_device_type = dt; prefs.get_devices(); break
    except Exception: pass
for d in prefs.devices: d.use = d.type != "CPU"
sc.cycles.device = "GPU"; sc.cycles.samples = SPP; sc.cycles.use_adaptive_sampling = False; sc.cycles.use_denoising = False
sc.cycles.max_bounces = 0; sc.cycles.diffuse_bounces = 0; sc.cycles.glossy_bounces = 0; sc.cycles.transmission_bounces = 0
sc.cycles.filter_width = 1.0; sc.cycles.seed = 0; sc.cycles.use_animated_seed = True
sc.world = bpy.data.worlds.new("w"); sc.world.color = (0, 0, 0)
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"; sc.view_settings.exposure = 0; sc.view_settings.gamma = 1
sc.render.resolution_x = RW; sc.render.resolution_y = RH; sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "HDR"
sc.render.fps = FPS; sc.frame_start = FS; sc.frame_end = FE
sc.render.filepath = os.path.join(OUT, "r_####")
print("cam devices", [(d.name, d.use) for d in prefs.devices], "verts", len(verts), flush=True)
bpy.ops.render.render(animation=True)
print("RENDER DONE", flush=True)

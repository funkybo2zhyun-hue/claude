# blender -b feathers_v50.blend -P render_gpu.py -- <outdir> <start> <end>
import bpy, sys
a = sys.argv[sys.argv.index('--')+1:]
out, s, e = a[0], int(a[1]), int(a[2])
pr = bpy.context.preferences.addons['cycles'].preferences
for t in ('OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
    try:
        pr.compute_device_type = t; pr.get_devices()
        if any(d.type == t for d in pr.devices): break
    except Exception: pass
for d in pr.devices: d.use = (d.type != 'CPU')
sc = bpy.context.scene; sc.cycles.device = 'GPU'
print('DEVICE', pr.compute_device_type, [d.name for d in pr.devices if d.use])
sc.frame_start, sc.frame_end = s, e
sc.render.filepath = out.rstrip('\\/') + '/f_'
bpy.ops.render.render(animation=True)

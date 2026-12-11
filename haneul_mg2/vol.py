import bpy, math, sys, os
argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
OUT=argv[0]; W=int(argv[1]); H=int(argv[2]); NF=int(argv[3]); FR=argv[4]
SAMP=int(os.environ.get('SAMP','16'))
L=100.0; CAMZ=6.0
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.resolution_x,sc.render.resolution_y=W,H; sc.render.fps=60
sc.frame_start,sc.frame_end=0,NF-1
sc.render.film_transparent=True
sc.view_settings.view_transform='Standard'
sc.render.engine='CYCLES'
cy=sc.cycles; cy.samples=SAMP; cy.use_denoising=True
try: cy.denoiser='OPENIMAGEDENOISE'
except: pass
cy.volume_step_rate=float(os.environ.get('VSTEP','2.0')); cy.volume_max_steps=256
cy.max_bounces=4; cy.volume_bounces=1; cy.transparent_max_bounces=16
if os.environ.get('GPU'):
    pr=bpy.context.preferences.addons['cycles'].preferences
    for t in ('OPTIX','CUDA'):
        try:
            pr.compute_device_type=t; pr.get_devices()
            for d in pr.devices: d.use=True
            cy.device='GPU'; print('GPU_DEVICE',t,[d.name for d in pr.devices if d.use]); break
        except Exception: pass
sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=0.5
# world: soft blue ambient (not visible: film transparent)
wd=bpy.data.worlds.new('w'); sc.world=wd; wd.use_nodes=True
bg=wd.node_tree.nodes['Background']; bg.inputs[0].default_value=(0.10,0.22,0.70,1); bg.inputs[1].default_value=0.9
# domain
bpy.ops.mesh.primitive_cube_add(size=1)
dom=bpy.context.object; dom.name='clouds'
dom.scale=(260,560,18); dom.location=(0,250,-6)
m=bpy.data.materials.new('cl'); m.use_nodes=True; nt=m.node_tree; N=nt.nodes; Lk=nt.links
for n in list(N): N.remove(n)
out=N.new('ShaderNodeOutputMaterial')
pv=N.new('ShaderNodeVolumePrincipled')
pv.inputs['Color'].default_value=(0.80,0.84,1.0,1)
pv.inputs['Anisotropy'].default_value=0.45
Lk.new(pv.outputs[0],out.inputs['Volume'])
tc=N.new('ShaderNodeTexCoord')
sep=N.new('ShaderNodeSeparateXYZ'); Lk.new(tc.outputs['Object'],sep.inputs[0])
# object coords are -0.5..0.5 scaled; build world coords via math
def mathn(op,a,b=None,v=None):
    n=N.new('ShaderNodeMath'); n.operation=op
    if isinstance(a,(int,float)): n.inputs[0].default_value=a
    else: Lk.new(a,n.inputs[0])
    if b is not None:
        if isinstance(b,(int,float)): n.inputs[1].default_value=b
        else: Lk.new(b,n.inputs[1])
    return n.outputs[0]
# world coords
wx=mathn('MULTIPLY',sep.outputs[0],260.0)
wy=mathn('ADD',mathn('MULTIPLY',sep.outputs[1],560.0),250.0)
wz=mathn('ADD',mathn('MULTIPLY',sep.outputs[2],18.0),-6.0)
def periodic_noise(scale,detail,rough,seedoff):
    # periodic in y with period L via circle mapping
    rc=L/(2*math.pi)
    ang=mathn('MULTIPLY',wy,2*math.pi/L)
    cx=mathn('MULTIPLY',mathn('COSINE',ang),rc*scale)
    cz=mathn('MULTIPLY',mathn('SINE',ang),rc*scale)
    comb=N.new('ShaderNodeCombineXYZ')
    Lk.new(mathn('ADD',mathn('MULTIPLY',wx,scale),seedoff),comb.inputs[0]); Lk.new(cx,comb.inputs[1]); Lk.new(cz,comb.inputs[2])
    nz=N.new('ShaderNodeTexNoise'); nz.noise_dimensions='4D'
    nz.inputs['Scale'].default_value=1.0; nz.inputs['Detail'].default_value=detail; nz.inputs['Roughness'].default_value=rough
    Lk.new(comb.outputs[0],nz.inputs['Vector']); Lk.new(mathn('MULTIPLY',wz,scale*1.6),nz.inputs['W'])
    return nz.outputs['Fac']
big=periodic_noise(0.035,2.0,0.45,0.0)
det=periodic_noise(0.14,4.0,0.55,37.0)
n=mathn('ADD',mathn('MULTIPLY',big,0.78),mathn('MULTIPLY',det,0.22))
# height threshold: z in [-15,3]; higher -> need more noise
hz=mathn('MULTIPLY',mathn('ADD',wz,15.0),1/18.0)   # 0 bottom .. 1 top
thr=mathn('ADD',mathn('MULTIPLY',hz,0.20),0.44)
d=mathn('MULTIPLY',mathn('SUBTRACT',n,thr),9.0)
d=mathn('MINIMUM',mathn('MAXIMUM',d,0.0),1.0)
# fade near box edges in x and z
d=mathn('MULTIPLY',d,mathn('MINIMUM',mathn('MULTIPLY',mathn('SUBTRACT',0.5,mathn('ABSOLUTE',sep.outputs[0])),12.0),1.0))
dens=mathn('MULTIPLY',d,float(os.environ.get('DENS','0.9')))
Lk.new(dens,pv.inputs['Density'])
dom.data.materials.append(m)
# lights: sun ahead & high (back/rim light from the star) + soft fill from camera side
def sun(rotx,rotz,col,e,ang):
    l=bpy.data.lights.new('s','SUN'); l.color=col; l.energy=e; l.angle=math.radians(ang)
    o=bpy.data.objects.new('s',l); sc.collection.objects.link(o); o.rotation_euler=(math.radians(rotx),0,math.radians(rotz))
sun(-62,0,(1.0,0.97,0.92),float(os.environ.get('KEY','4.5')),6)   # from ahead, high: rim/silver
sun(35,0,(0.55,0.62,1.0),0.6,20)    # fill from behind camera
# camera
cd=bpy.data.cameras.new('c'); cd.lens=22; cd.sensor_fit='HORIZONTAL'; cd.sensor_width=36; cd.clip_end=900
cam=bpy.data.objects.new('cam',cd); sc.collection.objects.link(cam); sc.camera=cam
for f in range(-3,NF+4):
    t=f/NF
    cam.location=(1.2*math.sin(2*math.pi*t),L*t,CAMZ+0.5*math.sin(2*math.pi*2*t+0.7))
    cam.rotation_euler=(math.radians(91.4+0.4*math.sin(2*math.pi*t+1.1)),math.radians(1.2*math.sin(2*math.pi*t)),0)
    cam.keyframe_insert('location',frame=f); cam.keyframe_insert('rotation_euler',frame=f)
for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action,'fcurves') else []:
    for k in fc.keyframe_points: k.interpolation='LINEAR'
os.makedirs(OUT,exist_ok=True)
frames=range(NF) if FR=='all' else [int(x) for x in FR.split(',')]
for f in frames:
    sc.frame_set(f); sc.render.filepath=os.path.join(OUT,'cl_%04d.png'%f)
    bpy.ops.render.render(write_still=True)

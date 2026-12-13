# Blender Mantaflow steam. blender -b --factory-startup -P sim.py -- cfg.json
import bpy, json, sys, os, math, time, numpy as np
cfg=json.load(open(sys.argv[sys.argv.index('--')+1],encoding='utf8'))
out=cfg['out']; N=cfg['frames']; os.makedirs(out,exist_ok=True)
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
sc=bpy.context.scene; sc.render.fps=30; sc.frame_start=1; sc.frame_end=N
W,D,H=cfg['size']
bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,H/2)); dom=bpy.context.object; dom.scale=(W,D,H)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
m=dom.modifiers.new('F','FLUID'); m.fluid_type='DOMAIN'; d=m.domain_settings
d.domain_type='GAS'; d.resolution_max=cfg['res']; d.time_scale=cfg['ts']
d.use_adaptive_domain=False; d.alpha=0.0; d.beta=cfg['beta']; d.vorticity=cfg['vort']
d.use_dissolve_smoke=True; d.dissolve_speed=cfg['diss']; d.use_dissolve_smoke_log=True
d.use_noise=False
for s in ('left','right','front','back','top','bottom'): setattr(d,'use_collision_border_'+s, s=='bottom')
d.cache_type='ALL'; d.cache_frame_start=1; d.cache_frame_end=N; d.cache_directory=os.path.join(out,'cache')
d.cache_data_format='OPENVDB'
for i,s in enumerate(cfg['src']):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24,radius=s['r'],depth=0.18,location=(s['x'],s.get('y',0),0.14)); f=bpy.context.object
    f.scale=(1,s.get('sy',.6),1)
    fm=f.modifiers.new('F','FLUID'); fm.fluid_type='FLOW'; fs=fm.flow_settings
    fs.flow_type='SMOKE'; fs.flow_behavior='INFLOW'; fs.density=s['d']; fs.temperature=s.get('t',1.0); fs.surface_distance=0.6
    fs.use_initial_velocity=True; fs.velocity_coord=(0,0,s.get('v',0.2))
    t=bpy.data.textures.new('n%d'%i,'CLOUDS'); t.noise_scale=s['r']*0.8; t.contrast=1.6
    fs.use_texture=True; fs.noise_texture=t; fs.texture_map_type='AUTO'; fs.texture_size=1.0
    # texture drifts and flow breathes: uneven puffs instead of a constant jet
    for k in (1,N): 
        fs.texture_offset=(k/30*0.35+i*3.1); fs.keyframe_insert('texture_offset',frame=k)
    rs=np.random.RandomState(cfg['seed']+i); ph=rs.rand(3)*6.28
    for k in range(1,N+1,10):
        q=k/30; fs.density=s['d']*(0.78+0.22*math.sin(q*2*math.pi/7.1+ph[0])+0.16*math.sin(q*2*math.pi/11.3+ph[1])); fs.keyframe_insert('density',frame=k)
def ff(kind,st,**k):
    bpy.ops.object.effector_add(type=kind,location=k.get('loc',(0,0,0)),rotation=k.get('rot',(0,0,0))); o=bpy.context.object; o.field.strength=st; return o
t=ff('TURBULENCE',cfg['turb'],loc=(0,0,0)); t.field.size=cfg['tsize']; t.field.flow=0
t.keyframe_insert('location',frame=1); t.location=(N/30*0.12,N/30*0.07,N/30*0.25); t.keyframe_insert('location',frame=N)
w=ff('WIND',0,rot=(0,math.pi/2,0),loc=(-W,0,H/2)); w.field.noise=0
for k in range(1,N+1,15):
    q=k/30; g=cfg['wind']*(0.5+0.35*math.sin(q*2*math.pi/13.7+cfg['seed'])+0.35*math.sin(q*2*math.pi/8.3+1.3*cfg['seed'])); w.field.strength=g; w.field.keyframe_insert('strength',frame=k)
u=ff('WIND',cfg.get('up',0),loc=(0,0,-.5))
for o in (t,w):
    if o.animation_data:
        pass
bpy.context.view_layer.objects.active=dom; dom.select_set(True)
t0=time.time(); bpy.ops.fluid.bake_all(); print('BAKED',time.time()-t0)
import openvdb,glob
fs=sorted(glob.glob(os.path.join(out,'cache','data','*.vdb')))
print('VDB',len(fs)); mm=None
g,_=openvdb.readAll(fs[len(fs)//2]); print([(x.name,x.evalActiveVoxelBoundingBox()) for x in g])
vs=max(W,D,H)/cfg['res']; nx,ny,nz=[int(round(v/vs)) for v in (W,D,H)]
mm=np.lib.format.open_memmap(os.path.join(out,'rho.npy'),'w+',np.uint8,(len(fs),nz,ny,nx))
for i,p in enumerate(fs):
    g=openvdb.read(p,'density'); a=np.zeros((nx,ny,nz),np.float32); g.copyToArray(a,ijk=(0,0,0))
    mm[i]=np.clip(a.transpose(2,1,0)*cfg.get('q',255),0,255).astype(np.uint8)
    if i%200==0: print('R',i,a.max(),a.mean())
mm.flush()

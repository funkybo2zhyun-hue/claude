# real-optics bokeh: varied-colour emitters seen through a slowly turning faceted crystal, round aperture, everything out of focus
import bpy, sys, math, random, os
a=sys.argv[sys.argv.index('--')+1:]
RX,RY,F0,F1,OUT=int(a[0]),int(a[1]),int(a[2]),int(a[3]),a[4]
NF=int(os.environ.get('NF','150')); SPP=int(os.environ.get('SPP','128')); SEED=int(os.environ.get('SEED','5'))
sc=bpy.context.scene
for o in list(bpy.data.objects): bpy.data.objects.remove(o,do_unlink=True)
sc.render.engine='CYCLES'; sc.cycles.device='CPU'
if os.environ.get('GPU','0')=='1':
    pr=bpy.context.preferences.addons['cycles'].preferences
    for t in ('OPTIX','CUDA','HIP','ONEAPI'):
        try:
            pr.compute_device_type=t; pr.get_devices()
            if any(d.type==t for d in pr.devices): break
        except Exception: pass
    for d in pr.devices: d.use=(d.type!='CPU')
    sc.cycles.device='GPU'; print('GPU',pr.compute_device_type,[d.name for d in pr.devices if d.use])
sc.cycles.samples=SPP; sc.cycles.use_denoising=os.environ.get('DN','0')=='1'; sc.cycles.seed=7; sc.cycles.sample_clamp_indirect=float(os.environ.get('CLAMP','2.0'))
sc.cycles.max_bounces=12; sc.cycles.transmission_bounces=12; sc.cycles.glossy_bounces=6; sc.cycles.caustics_refractive=True
sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=RX,RY,100
sc.view_settings.view_transform='Standard'
sc.render.image_settings.file_format='OPEN_EXR'; sc.render.image_settings.color_depth='16'; sc.render.image_settings.exr_codec='DWAA'
sc.frame_start,sc.frame_end=F0,F1; sc.render.use_overwrite=False; sc.render.use_placeholder=True
w=bpy.data.worlds.new('W'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(0,0,0,1)
cd=bpy.data.cameras.new('C'); cam=bpy.data.objects.new('C',cd); sc.collection.objects.link(cam); sc.camera=cam
cam.rotation_euler=(math.pi/2,0,0); cd.lens=50; cd.sensor_width=36; cd.sensor_fit='HORIZONTAL'; cd.clip_start=0.01
cd.dof.use_dof=True; cd.dof.focus_distance=30.0; cd.dof.aperture_fstop=1.4; cd.dof.aperture_blades=0   # ROUND aperture
T=2*math.tan(math.atan(18/50)); ASP=RY/RX
def at(u,v,d): return ((u-0.5)*d*T, d, (0.5-v)*d*T*ASP)
def emit(name,col,st):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear()
    o=nt.nodes.new('ShaderNodeOutputMaterial'); e=nt.nodes.new('ShaderNodeEmission'); e.inputs['Color'].default_value=(*col,1); e.inputs['Strength'].default_value=st
    nt.links.new(e.outputs[0],o.inputs['Surface']); return m
rnd=random.Random(SEED); TAU=2*math.pi
# muted but varied palette (linear-ish): cream, champagne, rose, lavender, steel blue, teal, amber, pale gold
# per-scene configs (approved v17 recipe; density/brightness rise with the song)
P=dict(rose=(1.0,0.64,0.62),lav=(0.80,0.70,1.0),teal=(0.55,0.86,0.84),amber=(1.0,0.70,0.38),steel=(0.58,0.73,1.0),champ=(0.96,0.80,0.60),cream=(1.0,0.90,0.76),grey=(0.90,0.89,0.88),gold=(1.0,0.80,0.45))
SC=dict(
 s11c=dict(pal=dict(cream=2,champ=2,amber=2,rose=1,lav=0.6,steel=0.6),cl=[(0.22,0.24,0.08,0.08,2),(0.50,0.20,0.06,0.06,1)],ne=8,heroes=[],K=[(2070,480,330),(300,560,260)]),
 s10d=dict(pal=dict(steel=2,lav=2,cream=1.5,teal=1,rose=0.8,champ=0.8),cl=[(0.40,0.20,0.06,0.07,2),(0.62,0.20,0.06,0.07,2),(0.06,0.28,0.04,0.10,1),(0.95,0.28,0.04,0.10,1)],ne=12,heroes=[((0.50,0.17,0.44),'lav')],K=[(679,449,330),(1329,561,170),(2005,483,290)]),
 s08c=dict(pal=dict(steel=2,teal=2,lav=1.5,cream=1.2,amber=1,rose=0.6),cl=[(0.28,0.20,0.07,0.07,2),(0.74,0.18,0.07,0.07,2),(0.92,0.50,0.04,0.06,1)],ne=14,heroes=[((0.25,0.22,0.44),'steel')],K=[(1340,320,170),(1300,660,260)]),
 s04c=dict(pal=dict(rose=2,lav=2,teal=2,amber=2,steel=2,champ=1.4,cream=0.8,grey=0.6),cl=[(0.32,0.22,0.06,0.07,2),(0.80,0.28,0.08,0.08,2),(0.90,0.62,0.04,0.06,1)],ne=16,heroes=[((0.82,0.30,0.42),'champ'),((0.36,0.16,0.46),'rose')],K=[(1330,140,190),(460,450,260),(1650,690,330)]),
 s14c=dict(pal=dict(gold=2.5,amber=2,rose=2,champ=2,lav=1.2,teal=1,steel=1,cream=1),cl=[(0.10,0.30,0.06,0.15,3),(0.90,0.30,0.06,0.15,3),(0.12,0.78,0.05,0.08,1),(0.88,0.78,0.05,0.08,1)],ne=22,heroes=[((0.10,0.26,0.40),'gold'),((0.90,0.42,0.42),'rose'),((0.15,0.72,0.48),'champ')],K=[(1330,730,700)]),
 s11c_v17=None)
CF=SC[os.environ.get('SCENE','s11c')]
PAL=[P[k] for k in CF['pal']]; PW=list(CF['pal'].values()); CL=CF['cl']
def ok(u,v): return all((u*2640-x)**2+(v*960-y)**2>r*r for x,y,r in CF['K']) and 0.01<u<0.99 and 0.01<v<0.99
E=[]
for i in range(CF['ne']):
    while True:
        cu,cv,su,sv,_=rnd.choices(CL,[c[4] for c in CL])[0]; u,v=rnd.gauss(cu,su),rnd.gauss(cv,sv)
        if ok(u,v): break
    E.append(dict(u=u,v=v,d=rnd.uniform(0.50,1.30),b=math.exp(rnd.gauss(0,0.40)),col=rnd.choices(PAL,PW)[0],hero=False,ph=rnd.random()*TAU,dr=rnd.uniform(0.01,0.025)))
for (u,v,d),cn in CF['heroes']:
    E.append(dict(u=u,v=v,d=d,b=3.4*(0.85/d)**2,col=P[cn],hero=True,ph=rnd.random()*TAU,dr=0.012))
HC=[]
for e in E:
    if e['hero']:   # bright core: smaller, hotter, whiter lights behind the hero on the same line of sight -> centre-weighted falloff
        for k,fd in enumerate([1.18+0.27*j for j in range(8)]):
            fb=0.38/fd**2   # each layer adds 0.38x the hero's per-pixel level -> many soft-edged steps = smooth centre-weighted falloff
            c=tuple(0.45*x+0.55 for x in e['col'])
            HC.append(dict(u=e['u'],v=e['v'],d=e['d']*fd,b=e['b']*fb*(e['d']/(e['d']*fd))**2*fd**2,col=c,hero=True,core=True,ph=e['ph'],dr=e['dr']))
E+=HC
for e in E:
    if not e['hero']: e['b']=e['b']*(0.9/e['d'])**2
q=sorted(e['b']*e['d']**2 for e in E if not e['hero'])[int(0.75*sum(1 for e in E if not e['hero']))]
for e in E: e['bright']=e['hero'] or e['b']*e['d']**2>=q
GROUP=os.environ.get('GROUP','all')
for i,e in enumerate(E):
    if GROUP=='bright' and not e['bright']: continue
    if GROUP=='rest' and e['bright']: continue
    d=e['d']; r=0.004*d
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r,segments=16,ring_count=8); s=bpy.context.active_object
    st=e['b']*8.0/(r*r)*1e-4*d*d*40
    s.data.materials.append(emit(f'E{i}',e['col'],st)); s.visible_shadow=False
    objs=[(s,0.0)]
    if e['hero'] and not e.get('core'):   # faint light tail below the hero disc: a short line of fading points (soft streak once defocused)
        for t in range(1,7):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=r,segments=12,ring_count=6); c=bpy.context.active_object
            c.data.materials.append(emit(f'T{i}_{t}',e['col'],st*0.10*(1-t/7)**1.5)); c.visible_shadow=False
            objs.append((c,0.025*t))
    for f in range(F0,F1+1):
        aa=TAU*(f-1)/NF
        for ob,dv in objs:
            ob.location=at(e['u']+e['dr']*math.sin(aa+e['ph']),e['v']+dv+0.6*e['dr']*math.cos(aa+e['ph']),d); ob.keyframe_insert('location',frame=f)
# faceted crystal close to the lens: icosphere with flat facets + a ridged plate, glass with dispersion
gm=bpy.data.materials.new('Glass'); gm.use_nodes=True; nt=gm.node_tree; nt.nodes.clear()
o=nt.nodes.new('ShaderNodeOutputMaterial')
g=nt.nodes.new('ShaderNodeBsdfGlass'); g.inputs['Color'].default_value=(1,1,1,1); g.inputs['Roughness'].default_value=0.0
g.inputs['IOR'].default_value=float(os.environ.get('IOR','1.50'))   # spectral split: render 3 times (IOR per channel) and take one channel from each
nt.links.new(g.outputs[0],o.inputs['Surface'])
# rippled glass sheet just in front of the lens (like reeded/crystal glass): streaks + prism edges inside every disc
dg=float(os.environ.get('DG','0.12'))
USE_SHEET=os.environ.get('SHEET','0')=='1'
bpy.ops.mesh.primitive_grid_add(x_subdivisions=220,y_subdivisions=90,size=1); gl=bpy.context.active_object
gl.scale=(dg*T*3.0, dg*T*3.0, 1); gl.rotation_euler=(math.pi/2,0,0); gl.location=(0,dg,0)
tx=bpy.data.textures.new('rip','CLOUDS'); tx.noise_scale=float(os.environ.get('RS','0.12')); tx.noise_depth=1
dm=gl.modifiers.new('d','DISPLACE'); dm.texture=tx; dm.strength=float(os.environ.get('RA','0.004')); dm.texture_coords='LOCAL'
sm=gl.modifiers.new('s','SOLIDIFY'); sm.thickness=0.003
gl.data.materials.append(gm)
if not USE_SHEET: gl.hide_render=True
for p in gl.data.polygons: p.use_smooth=True
for f in range(F0,F1+1):
    aa=TAU*(f-1)/NF
    gl.location=(0.004*math.sin(aa),dg,0.003*math.cos(aa)); gl.keyframe_insert('location',frame=f)
# thin glass wedges (small apex angle, like the bevel of cut crystal) partly covering the view: per-channel IOR -> thin rainbow band on one edge of the discs seen through them
import bmesh
def wedge(name,wd,ht,th,ang):
    me=bpy.data.meshes.new(name); bm=bmesh.new()
    t2=th+wd*math.tan(ang)
    V=[(-wd/2,0,-ht/2),(wd/2,0,-ht/2),(wd/2,0,ht/2),(-wd/2,0,ht/2),(-wd/2,th,-ht/2),(wd/2,t2,-ht/2),(wd/2,t2,ht/2),(-wd/2,th,ht/2)]
    vs=[bm.verts.new(v) for v in V]
    for f in ((0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)): bm.faces.new([vs[i] for i in f])
    bm.to_mesh(me); bm.free(); ob=bpy.data.objects.new(name,me); sc.collection.objects.link(ob); return ob
WA=float(os.environ.get('WA','0.07'))
for k,(pu,pv,rot) in enumerate([(0.5,0.5,0.6)] if os.environ.get('WEDGE','1')=='1' else []):
    pr=wedge(f'W{k}',0.40,0.25,0.003,WA); pr.data.materials.append(gm)
    ph=k*2.1
    for f in range(F0,F1+1):
        aa=TAU*(f-1)/NF
        pr.location=at(pu,pv,0.10); pr.rotation_euler=(0,rot+0.2*math.sin(aa+ph),0)
        pr.keyframe_insert('location',frame=f); pr.keyframe_insert('rotation_euler',frame=f)
# dusty / uneven front element: a transparent plate 2 cm in front of the lens is so far out of focus that its texture
# becomes the aperture texture of every disc (mottling, faint streaks, one side brighter), like a real lens with a smudged front element
if os.environ.get('TEX','1')=='1':
    bpy.ops.mesh.primitive_plane_add(size=1); pl=bpy.context.active_object
    pl.scale=(0.11,0.08,1); pl.rotation_euler=(math.pi/2,0,0)
    tm=bpy.data.materials.new('Dust'); tm.use_nodes=True; nt=tm.node_tree; nt.nodes.clear()
    o=nt.nodes.new('ShaderNodeOutputMaterial'); tr=nt.nodes.new('ShaderNodeBsdfTransparent')
    tc=nt.nodes.new('ShaderNodeTexCoord')
    nz=nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=float(os.environ.get('TS','14')); nz.inputs['Detail'].default_value=6; nz.inputs['Roughness'].default_value=0.62
    cr=nt.nodes.new('ShaderNodeValToRGB'); cr.color_ramp.elements[0].position=0.30; cr.color_ramp.elements[0].color=(0.42,0.42,0.42,1); cr.color_ramp.elements[1].position=0.68; cr.color_ramp.elements[1].color=(1,1,1,1)
    wv=nt.nodes.new('ShaderNodeTexWave'); wv.inputs['Scale'].default_value=2.5; wv.inputs['Distortion'].default_value=7.0; wv.inputs['Detail'].default_value=3
    cw=nt.nodes.new('ShaderNodeValToRGB'); cw.color_ramp.elements[0].color=(0.80,0.80,0.80,1); cw.color_ramp.elements[1].color=(1,1,1,1)
    sx=nt.nodes.new('ShaderNodeSeparateXYZ'); gm2=nt.nodes.new('ShaderNodeMapRange'); gm2.inputs['From Min'].default_value=-0.5; gm2.inputs['From Max'].default_value=0.5; gm2.inputs['To Min'].default_value=0.45; gm2.inputs['To Max'].default_value=1.0
    m1=nt.nodes.new('ShaderNodeMix'); m1.data_type='RGBA'; m1.blend_type='MULTIPLY'; m1.inputs['Factor'].default_value=1
    m2=nt.nodes.new('ShaderNodeMix'); m2.data_type='RGBA'; m2.blend_type='MULTIPLY'; m2.inputs['Factor'].default_value=1
    L=nt.links.new
    L(tc.outputs['Object'],nz.inputs['Vector']); L(tc.outputs['Object'],wv.inputs['Vector']); L(tc.outputs['Object'],sx.inputs[0])
    L(nz.outputs['Fac'],cr.inputs['Fac']); L(wv.outputs['Fac'],cw.inputs['Fac'])
    L(sx.outputs[0],gm2.inputs['Value'])
    L(cr.outputs['Color'],m1.inputs[6]); L(cw.outputs['Color'],m1.inputs[7])
    L(m1.outputs[2],m2.inputs[6]); L(gm2.outputs[0],m2.inputs[7])
    L(m2.outputs[2],tr.inputs['Color']); L(tr.outputs[0],o.inputs['Surface'])
    pl.data.materials.append(tm); pl.visible_shadow=False
    for f in range(F0,F1+1):
        aa=TAU*(f-1)/NF
        pl.location=(0.003*math.sin(aa),0.06,0.0025*math.cos(aa)); pl.keyframe_insert('location',frame=f)
sc.render.filepath=OUT.rstrip('/')+'/f_'
bpy.ops.render.render(animation=True)

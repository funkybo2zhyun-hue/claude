# Blender carousel pop-up book. usage: python carbl.py out_dir W H f0 f1 [samples]
import bpy,bmesh,math,sys,os,numpy as np,json
sys.path.insert(0,os.path.dirname(__file__))
def spring(drive,fps,f0,zeta,reps=4):
    n=len(drive); w=2*np.pi*f0; dt=1/fps
    x=drive[0]; v=0.0; out=np.zeros(n); sub=8; h=dt/sub
    for r in range(reps):
        for i in range(n):
            d=drive[i]
            for _ in range(sub):
                a=w*w*(d-x)-2*zeta*w*v; v+=a*h; x+=v*h
            out[i]=x
    return out
D=os.environ.get('CAR_DIR',os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','car'))+'/'
A=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
out,W,H,f0,f1=A[0],int(A[1]),int(A[2]),int(A[3]),int(A[4])
SPP=int(A[5]) if len(A)>5 else 24
os.makedirs(out,exist_ok=True)
FPS=int(os.environ.get('FPS','30'));BPM=118;BEAT=60/BPM;NB=32;T=NB*BEAT;N=round(T*FPS)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.engine='CYCLES';sc.cycles.samples=SPP
DEV=os.environ.get('DEV','CPU')
if DEV!='CPU':
    pr=bpy.context.preferences.addons['cycles'].preferences;pr.compute_device_type=DEV;pr.get_devices()
    for d in pr.devices: d.use=(d.type!='CPU')
    sc.cycles.device='GPU'
else: sc.cycles.device='CPU'
sc.render.use_motion_blur=True;sc.render.motion_blur_shutter=0.5
sc.render.fps=FPS
sc.cycles.use_denoising=True
try: sc.cycles.denoiser='OPENIMAGEDENOISE'
except: pass
sc.render.resolution_x=W;sc.render.resolution_y=H;sc.render.film_transparent=False
sc.view_settings.view_transform='Standard'
sc.cycles.max_bounces=4
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True
w.node_tree.nodes['Background'].inputs[0].default_value=(0.005,0.007,0.018,1);w.node_tree.nodes['Background'].inputs[1].default_value=1.0
def img(p):
    return bpy.data.images.load(p,check_existing=True)
def mat_tex(name,path,rough=0.85,alpha=False,emis_path=None,back=None,emis=0.0):
    m=bpy.data.materials.new(name);m.use_nodes=True;nt=m.node_tree;N_=nt.nodes;L=nt.links
    b=N_['Principled BSDF'];b.inputs['Roughness'].default_value=rough
    t=N_.new('ShaderNodeTexImage');t.image=img(path);t.interpolation='Cubic'
    col=t.outputs['Color'];al=t.outputs['Alpha']
    if back:
        tb=N_.new('ShaderNodeTexImage');tb.image=img(back);tb.interpolation='Cubic'
        uv=N_.new('ShaderNodeUVMap');sep=N_.new('ShaderNodeSeparateXYZ');comb=N_.new('ShaderNodeCombineXYZ');mth=N_.new('ShaderNodeMath');mth.operation='SUBTRACT';mth.inputs[0].default_value=1.0
        L.new(uv.outputs[0],sep.inputs[0]);L.new(sep.outputs[0],mth.inputs[1]);L.new(mth.outputs[0],comb.inputs[0]);L.new(sep.outputs[1],comb.inputs[1]);L.new(comb.outputs[0],tb.inputs[0])
        geo=N_.new('ShaderNodeNewGeometry')
        mc=N_.new('ShaderNodeMix');mc.data_type='RGBA';L.new(geo.outputs['Backfacing'],mc.inputs[0]);L.new(col,mc.inputs[6]);L.new(tb.outputs['Color'],mc.inputs[7]);col=mc.outputs[2]
        ma=N_.new('ShaderNodeMix');ma.data_type='FLOAT';L.new(geo.outputs['Backfacing'],ma.inputs[0]);L.new(al,ma.inputs[2]);L.new(tb.outputs['Alpha'],ma.inputs[3]);al=ma.outputs[0]
    L.new(col,b.inputs['Base Color'])
    if alpha: L.new(al,b.inputs['Alpha'])
    if emis>0:
        # windows: warm orange pixels glow
        sepc=N_.new('ShaderNodeSeparateColor');L.new(col,sepc.inputs[0])
        sub=N_.new('ShaderNodeMath');sub.operation='SUBTRACT';L.new(sepc.outputs[0],sub.inputs[0]);L.new(sepc.outputs[2],sub.inputs[1])
        mr=N_.new('ShaderNodeMapRange');mr.inputs[1].default_value=0.36;mr.inputs[2].default_value=0.55;mr.inputs[4].default_value=1.6;L.new(sub.outputs[0],mr.inputs[0])
        L.new(col,b.inputs['Emission Color']);L.new(mr.outputs[0],b.inputs['Emission Strength'])
        m['emis_node']=mr.name
    return m
def plane(name,wd,ht,mat):
    me=bpy.data.meshes.new(name);bm=bmesh.new()
    vs=[bm.verts.new(v) for v in [(-wd/2,0,0),(wd/2,0,0),(wd/2,0,ht),(-wd/2,0,ht)]]
    f=bm.faces.new(vs);uvl=bm.loops.layers.uv.new()
    for l,uv in zip(f.loops,[(0,0),(1,0),(1,1),(0,1)]): l[uvl].uv=uv
    bm.to_mesh(me);ob=bpy.data.objects.new(name,me);ob.data.materials.append(mat);sc.collection.objects.link(ob);return ob
# ---------- book base ----------
book=bpy.data.objects.new('book',None);sc.collection.objects.link(book)
NS=16;Rp,Rv=1.0,0.90;TOP=0.0;STK=0.06
me=bpy.data.meshes.new('top');bm=bmesh.new();uvl=bm.loops.layers.uv.new()
c=bm.verts.new((0,0,TOP+0.004))
outer=[]
for i in range(NS*2):
    a=i*math.pi/NS; r=Rp if i%2==0 else Rv; z=TOP+(0.0 if i%2==0 else -0.03)
    outer.append(bm.verts.new((r*math.cos(a),r*math.sin(a),z)))
ext=1.1
for i in range(NS*2):
    f=bm.faces.new([c,outer[i],outer[(i+1)%(NS*2)]])
    for l in f.loops: l[uvl].uv=((l.vert.co.x+ext)/(2*ext),(l.vert.co.y+ext)/(2*ext))
bm.to_mesh(me);topo=bpy.data.objects.new('top',me);topo.data.materials.append(mat_tex('top',D+'tex/top.png',0.9));sc.collection.objects.link(topo);topo.parent=book
# page-stack side walls
me=bpy.data.meshes.new('side');bm=bmesh.new();uvl=bm.loops.layers.uv.new()
per=0
for i in range(NS*2):
    a0=i*math.pi/NS;a1=(i+1)*math.pi/NS
    r0=Rp if i%2==0 else Rv; r1=Rp if (i+1)%2==0 else Rv
    z0=TOP+(0.0 if i%2==0 else -0.03); z1=TOP+(0.0 if (i+1)%2==0 else -0.03)
    p0=(r0*math.cos(a0),r0*math.sin(a0));p1=(r1*math.cos(a1),r1*math.sin(a1))
    v=[bm.verts.new((p0[0],p0[1],-STK)),bm.verts.new((p1[0],p1[1],-STK)),bm.verts.new((p1[0],p1[1],z1)),bm.verts.new((p0[0],p0[1],z0))]
    f=bm.faces.new(v);L_=math.dist(p0,p1)
    for l,uv in zip(f.loops,[(per,0),(per+L_,0),(per+L_,1),(per,1)]): l[uvl].uv=(uv[0]*1.2,uv[1])
    per+=L_
bm.to_mesh(me);side=bpy.data.objects.new('side',me);side.data.materials.append(mat_tex('stack',D+'tex/stack.png',0.95));sc.collection.objects.link(side);side.parent=book
# cover board
bpy.ops.mesh.primitive_cylinder_add(vertices=96,radius=1.04,depth=0.02,location=(0,0,-STK-0.01));cov=bpy.context.object;cov.parent=book
mc=bpy.data.materials.new('cover');mc.use_nodes=True;mc.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0.02,0.015,0.012,1);mc.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=0.6;cov.data.materials.append(mc)
# table / backdrop
bpy.ops.mesh.primitive_plane_add(size=30,location=(0,0,-STK-0.02));tb=bpy.context.object
mt=bpy.data.materials.new('table');mt.use_nodes=True;mt.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(0.007,0.009,0.02,1);mt.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value=0.9;tb.data.materials.append(mt)
# ---------- cards ----------
meta={d['name']:d for d in json.load(open(D+'cards/meta.json'))}
PXU=1/780.  # source px -> world units (book radius ~780px)
def card_dims(n):
    im_=img(D+f'cards/{n}.png');return im_.size[0],im_.size[1]
faces=['h_fl','h_fr','h_r','h_br','h_fl_m','h_fr_m','h_r_m','h_br_m']
rs=np.random.RandomState(4)
cards=[]
ring=[]
for k in range(12): ring.append((math.radians(k*30+15),0.80,1.30,faces[k%8],faces[(k+3)%8],rs.uniform(-22,22)))
for k in range(6): ring.append((math.radians(k*60+45),0.50,0.95,faces[(k+5)%8],faces[(k+1)%8],rs.uniform(-30,30)))
for k,(th,r,SCALE,fa,ba,yaw) in enumerate(ring):
    wpx,hpx=card_dims(fa.replace('_m',''))
    wd,ht=wpx*PXU*SCALE,hpx*PXU*SCALE
    m=mat_tex(f'c{k}',D+f'cards/{fa}.png',0.8,alpha=True,back=D+f'cards/{ba}.png',emis=1)
    ob=plane(f'card{k}',wd,ht,m)
    piv=bpy.data.objects.new(f'piv{k}',None);sc.collection.objects.link(piv);piv.parent=book
    piv.location=(r*math.cos(th),r*math.sin(th),0);piv.rotation_euler=(0,0,th-math.pi/2+math.radians(yaw))
    ob.parent=piv;ob.rotation_euler=(0,0,math.pi)
    cards.append((piv,ob,th))
# tree: two crossed cards on the axis
tw_,th_=card_dims('tree');tH=float(os.environ.get('TREE_H','0.85'));tW=tH*tw_/th_
mtree=mat_tex('tree',D+'cards/tree.png',0.95,alpha=True,back=D+'cards/tree.png')
_nt=mtree.node_tree;_b=_nt.nodes['Principled BSDF']
_lk=[l for l in _nt.links if l.to_socket==_b.inputs['Base Color']][0];_src=_lk.from_socket;_nt.links.remove(_lk)
_mm=_nt.nodes.new('ShaderNodeMix');_mm.data_type='RGBA';_mm.blend_type='MULTIPLY';_mm.inputs[0].default_value=1.0
_nt.links.new(_src,_mm.inputs[6]);_mm.inputs[7].default_value=(0.5,0.52,0.6,1);_nt.links.new(_mm.outputs[2],_b.inputs['Base Color'])
try: _b.inputs['Specular IOR Level'].default_value=0.1
except Exception: pass
tpiv=bpy.data.objects.new('tpiv',None);sc.collection.objects.link(tpiv);tpiv.parent=book
t1=plane('tree1',tW,tH,mtree);t1.parent=tpiv
t2=plane('tree2',tW,tH,mtree);t2.parent=tpiv;t2.rotation_euler=(0,0,math.pi/2)
# couple + lamp on inner ring
extra=[]
for nm,th,r,s in [('couple',math.radians(-60),0.36,1.3),('lamp',math.radians(-120),0.38,1.5),('couple',math.radians(120),0.36,1.3),('lamp',math.radians(60),0.38,1.5)]:
    wpx,hpx=card_dims(nm);m=mat_tex(f'{nm}{th}',D+f'cards/{nm}.png',0.8,alpha=True,back=D+f'cards/{nm}.png',emis=1 if nm=='lamp' else 0)
    ob=plane(f'{nm}{th}',wpx*PXU*s,hpx*PXU*s,m)
    piv=bpy.data.objects.new('p'+nm,None);sc.collection.objects.link(piv);piv.parent=book
    piv.location=(r*math.cos(th),r*math.sin(th),0);piv.rotation_euler=(0,0,th-math.pi/2);ob.parent=piv;ob.rotation_euler=(0,0,math.pi)
    extra.append((piv,ob,th))
    if nm=='lamp':
        bpy.ops.object.light_add(type='POINT',location=(0,0.02,hpx*PXU*s*0.8));lp=bpy.context.object;lp.parent=piv
        lp.data.energy=3.0;lp.data.color=(1.0,0.55,0.25);lp.data.shadow_soft_size=0.05
# ---------- lights + camera ----------
bpy.ops.object.light_add(type='AREA',location=(-1.2,-3.0,2.6));key=bpy.context.object;key.data.size=2.5;key.data.energy=260;key.data.color=(1.0,0.93,0.85)
key.rotation_euler=(math.radians(50),0,math.radians(-22))
bpy.ops.object.light_add(type='AREA',location=(2.5,1.5,2.0));rim=bpy.context.object;rim.data.size=2;rim.data.energy=70;rim.data.color=(0.6,0.7,1.0)
rim.rotation_euler=(math.radians(-45),math.radians(35),0)
bpy.ops.object.camera_add(location=(0,-5.6,2.2));cam=bpy.context.object;sc.camera=cam
cam.data.lens=57;cam.data.sensor_width=36;cam.data.dof.use_dof=True;cam.data.dof.focus_distance=5.6;cam.data.dof.aperture_fstop=2.0
import mathutils
tgt=mathutils.Vector((0,0,0.2));d=tgt-cam.location;cam.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
# ---------- motion ----------
t=np.arange(N)/N*T
step=2*BEAT; nsteps=int(NB/2)
deg_per=360/nsteps
# eased stair: move during first 0.55 beat of each 2-beat slot
ph=(t%step)/step; k_=np.floor(t/step)
mv=np.clip(ph/(0.55*BEAT/step),0,1); ease=mv*mv*(3-2*mv)
stair=(k_+ease)*deg_per
lin=t/T*360
dev=stair-lin
dev_s=spring(dev,FPS,f0=3.2,zeta=0.5)
ang=lin+dev_s
acc=np.gradient(np.gradient(ang))*FPS*FPS  # deg/s^2
np.save(out+'/ang.npy',ang)
# ---------- snow (paper flakes, world space, periodic) ----------
rs2=np.random.RandomState(11)
def flake_mat(name,bright):
    m=bpy.data.materials.new(name);m.use_nodes=True;nt=m.node_tree;b=nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value=(0.93*bright,0.88*bright,0.78*bright,1);b.inputs['Roughness'].default_value=0.9
    b.inputs['Emission Color'].default_value=(1,0.93,0.82,1);b.inputs['Emission Strength'].default_value=0.1*bright
    return m
fm=[flake_mat('fl%d'%i,0.75+0.12*i) for i in range(3)]
flakes=[]
HZ=2.6;Z0=-0.1
for i in range(int(os.environ.get('NSNOW','420'))):
    r=rs2.uniform(0.005,0.014) if rs2.rand()<0.85 else rs2.uniform(0.016,0.028)
    bpy.ops.mesh.primitive_circle_add(vertices=24,radius=r,fill_type='NGON',location=(0,0,0))
    ob=bpy.context.object;ob.data.materials.append(fm[i%3]);ob.cycles.use_motion_blur=False
    x0=rs2.uniform(-2.6,2.6);y0=rs2.uniform(-2.2,2.6);z0=rs2.uniform(0,HZ)
    k=rs2.randint(2,5)  # integer wraps per loop
    flakes.append((ob,x0,y0,z0,k,rs2.uniform(0.05,0.18),rs2.randint(1,4),rs2.uniform(0,6.28),rs2.randint(1,4),rs2.uniform(0,6.28)))
def snow_at(f):
    u=f/N
    for ob,x0,y0,z0,k,ax,kx,px,kr,pr_ in flakes:
        z=Z0+((z0-k*HZ*u)%HZ)
        # swirl: flakes are dragged around by the spinning book (tangential), periodic
        sw=math.radians((ang[f%N]-lin[f%N])*0.6)
        c,s_=math.cos(sw),math.sin(sw)
        x=x0+ax*math.sin(2*math.pi*kx*u+px);y=y0
        ob.location=(x*c-y*s_,x*s_+y*c,z)
        ob.rotation_euler=(2*math.pi*kr*u+pr_,math.pi*0.5+0.6*math.sin(2*math.pi*u+pr_),2*math.pi*u*kr)
# card pop: each card does a spring jump when its step lands (every 2 beats), back->front lag
pop_drive=np.zeros(N)
for i in range(N):
    ph_=((t[i]-0.55*BEAT)%step)/step
    pop_drive[i]=1.0 if ph_<0.08 else 0.0
pop=spring(pop_drive,FPS,f0=4.0,zeta=0.35)
pop=pop-pop.min()
def pose(f):
    a=ang[f%N]+360*(f//N)
    book.rotation_euler=(0,0,math.radians(a))
    for j,(piv,ob,th) in enumerate(cards):
        world=th+math.radians(a)
        front=0.5+0.5*math.cos(world+math.pi/2)
        fold=math.radians(34)*(1-front)**1.5
        lag=int(round((0.10+0.03*(j%3))*FPS))
        sw=acc[(f-lag)%N]*-0.0009
        jl=int(round((0.04+0.5*(1-front)*0.2)*FPS))
        hop=pop[(f-jl)%N]*math.radians(14)*(0.4+0.6*front)
        ob.rotation_euler=(-(fold)+hop,math.radians(sw),math.pi)
        ob.scale=(1,1,1+0.10*pop[(f-jl)%N]*front)
    for j,(piv,ob,th) in enumerate(extra):
        lag=int(round(0.13*FPS));sw=acc[(f-lag)%N]*-0.0012
        ob.rotation_euler=(0,math.radians(sw),math.pi)
    lagT=int(round(0.17*FPS))
    tpiv.rotation_euler=(math.radians(acc[(f-lagT)%N]*0.0006),0,0)
    snow_at(f)
objs=[book]+[c[1] for c in cards]+[e[1] for e in extra]+[tpiv]+[fl[0] for fl in flakes]
for f in range(f0-2,f1+2):
    pose(f)
    for o in objs:
        o.keyframe_insert('location',frame=f);o.keyframe_insert('rotation_euler',frame=f);o.keyframe_insert('scale',frame=f)
for f in range(f0,f1):
    sc.frame_set(f)
    sc.render.filepath=f'{out}/f{f:04d}.png'
    bpy.ops.render.render(write_still=True)
    print('frame',f,flush=True)

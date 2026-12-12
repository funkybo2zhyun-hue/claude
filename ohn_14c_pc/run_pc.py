# Run on the PC with:  python run_pc.py "<path to blender.exe>"   (from this folder; needs ffmpeg on PATH or set FF)
# 1) renders 4 bokeh passes (150 frames, 1320x480 EXR) on the GPU with the APPROVED v17 settings, resumable
# 2) composites over the 11C base with Blender's own python (numpy only) -> OHN_11C_v17_5s.mp4 in this folder
import os, sys, subprocess
B=sys.argv[1]; HERE=os.path.dirname(os.path.abspath(__file__)); FF=os.environ.get('FF','ffmpeg')
GB=os.path.join(HERE,'glass_scene.py')
base=dict(os.environ, TS='8', DN='1', NF='150', GPU='1', SCENE='s14c', GAIN='0.7', FSP='1.7', BASE='base14c_30.mkv')
passes=[('rest',dict(GROUP='rest',WEDGE='0',SHEET='0',SPP='256',IOR='1.50'))]+[('b'+n,dict(CLAMP='0',GROUP='bright',WEDGE='1',SHEET='0',WA='0.05',IOR=i,SPP='384')) for n,i in (('R','1.50'),('G','1.585'),('B','1.67'))]
for name,env in passes:
    out=os.path.join(HERE,name); os.makedirs(out,exist_ok=True)
    for f in os.listdir(out):   # drop placeholders left by an interrupted run
        fp=os.path.join(out,f)
        if os.path.getsize(fp)<10000: os.remove(fp)
    if len([f for f in os.listdir(out) if f.endswith('.exr')])>=150: print('skip',name); continue
    e=dict(base,**env); print('render',name,flush=True)
    subprocess.run([B,'-b','--python',GB,'--','1320','480','1','150',out],env=e,check=True)
subprocess.run([B,'-b','--python-exit-code','1','--python',os.path.join(HERE,'pcomp_scene.py'),'--',HERE,FF],env=base,check=True)

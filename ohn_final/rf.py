# rf.py scene F0 F1 out.mkv : render frames [F0,F1) of the 2640x960 60fps loop losslessly (libx264rgb qp0)
import os,sys,importlib,subprocess,numpy as np
os.environ.setdefault('OMP_NUM_THREADS','1')
name,F0,F1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
sys.argv=[sys.argv[0],'full']
from kit import T
m=importlib.import_module('s'+name)
frame,(W,H)=m.build(1.0)
N=round(T*60)
FF=os.environ.get('FFMPEG','ffmpeg')
p=subprocess.Popen([FF,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-','-c:v','libx264rgb','-qp','0','-preset','ultrafast',out],stdin=subprocess.PIPE)
for i in range(F0,F1):
    p.stdin.write((np.clip(frame(i*T/N),0,1)*255).astype(np.uint8).tobytes())
p.stdin.close(); assert p.wait()==0

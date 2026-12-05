# 파스텔 Jeju loop final: renders 2640x960 60fps 2240 frames (64 beats @105 BPM-loop), then ProRes 422 HQ, HAP Q, H.264.
# usage: python run_pc.py OUTDIR      (needs numpy, opencv-python, ffmpeg with prores_ks + hap; set FFMPEG=path if not on PATH)
import os, sys, subprocess
here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
FF=os.environ.get('FFMPEG','ffmpeg'); L=2240; NP=int(os.environ.get('NPROC','4'))
env=dict(os.environ,DIR='lr',OMP_NUM_THREADS='1')
ps=[]
for i in range(NP):
    a,b=L*i//NP,L*(i+1)//NP
    ps.append(subprocess.Popen([sys.executable,'scene_final.py',f'chunk{i}.mkv',str(L)],env=dict(env,F0=str(a),F1=str(b))))
for p in ps: assert p.wait()==0
open('chunks.txt','w').write(''.join(f"file 'chunk{i}.mkv'\n" for i in range(NP)))
subprocess.check_call([FF,'-y','-loglevel','error','-f','concat','-i','chunks.txt','-c','copy','masterLL.mkv'])
N=os.path.join(out,'pastel_jeju_2640x960_60fps')
subprocess.check_call([FF,'-y','-loglevel','error','-i','masterLL.mkv','-c:v','prores_ks','-profile:v','3','-pix_fmt','yuv422p10le','-vendor','apl0',N+'_ProRes422HQ.mov'])
subprocess.check_call([FF,'-y','-loglevel','error','-i','masterLL.mkv','-c:v','hap','-format','hap_q','-chunks','4',N+'_HAPQ.mov'])
subprocess.check_call([FF,'-y','-loglevel','error','-i','masterLL.mkv','-c:v','libx264','-preset','slow','-crf','14','-x264-params',
  'keyint=2240:min-keyint=2240:scenecut=0:qcomp=1.0:mbtree=0:ipratio=1:pbratio=1:zones=0,0,q=1/2229,2239,q=1','-pix_fmt','yuv420p','-movflags','+faststart',N+'_H264.mp4'])
for i in range(NP): os.remove(f'chunk{i}.mkv')
print('done',out)

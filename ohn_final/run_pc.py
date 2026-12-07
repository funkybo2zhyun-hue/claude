# Oh Holy Night LED loops — final render on the PC.
# usage: python run_pc.py OUTDIR [14c 04c 11c 08c 10d]
#   env: NPROC (default 4 parallel chunk processes), FFMPEG (path to ffmpeg with prores_ks + hap)
# Renders each scene 2640x960 60fps, 1952 frames (8 bars, seamless forward loop), lossless chunks -> master,
# checks against cloud reference frames, encodes ProRes 422 HQ / HAP Q / H.264, then writes QC numbers + sheets to OUTDIR\_QC.
import os, sys, subprocess, json, time
here=os.path.dirname(os.path.abspath(__file__)); os.chdir(here)
out=os.path.abspath(sys.argv[1]); os.makedirs(out,exist_ok=True); qd=os.path.join(out,'_QC'); os.makedirs(qd,exist_ok=True)
scenes=sys.argv[2:] or ['14c','04c','11c','08c','10d']
FF=os.environ.get('FFMPEG','ffmpeg'); NP=int(os.environ.get('NPROC','4')); L=1952
env=dict(os.environ,OMP_NUM_THREADS='1',FFMPEG=FF)
log=open(os.path.join(qd,'run_log.txt'),'a',encoding='utf-8')
def say(*a):
    s=time.strftime('%H:%M:%S ')+' '.join(map(str,a)); print(s,flush=True); log.write(s+'\n'); log.flush()
for sc in scenes:
    t0=time.time(); say('render',sc)
    ps=[]
    for i in range(NP):
        a,b=L*i//NP,L*(i+1)//NP
        ps.append(subprocess.Popen([sys.executable,'rf.py',sc,str(a),str(b),f'chunk_{sc}_{i}.mkv'],env=env))
    for p in ps: assert p.wait()==0, 'chunk failed'
    open('chunks.txt','w').write(''.join(f"file 'chunk_{sc}_{i}.mkv'\n" for i in range(NP)))
    m=f'master_{sc}.mkv'
    subprocess.check_call([FF,'-y','-loglevel','error','-f','concat','-safe','0','-i','chunks.txt','-c','copy',m])
    for i in range(NP): os.remove(f'chunk_{sc}_{i}.mkv')
    say('rendered',sc,round(time.time()-t0),'s')
    N=os.path.join(out,f'OHN_{sc.upper()}_2640x960_60fps')
    subprocess.check_call([FF,'-y','-loglevel','error','-i',m,'-c:v','prores_ks','-profile:v','3','-pix_fmt','yuv422p10le','-vendor','apl0',N+'_ProRes422HQ.mov'])
    subprocess.check_call([FF,'-y','-loglevel','error','-i',m,'-c:v','hap','-format','hap_q','-chunks','4',N+'_HAPQ.mov'])
    subprocess.check_call([FF,'-y','-loglevel','error','-i',m,'-c:v','libx264','-preset','slow','-crf','14','-x264-params',
      f'keyint={L}:min-keyint={L}:scenecut=0:qcomp=1.0:mbtree=0:ipratio=1:pbratio=1:aq-mode=0:zones=0,0,q=1/{L-11},{L-1},q=1','-pix_fmt','yuv420p','-movflags','+faststart',N+'_H264.mp4'])
    say('encoded',sc)
    r=subprocess.run([sys.executable,'qc.py',m,sc,qd,N+'_H264.mp4'],env=env,capture_output=True,text=True)
    say(r.stdout.strip(),r.stderr.strip()[-500:])
say('ALL DONE',out)

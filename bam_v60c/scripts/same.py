# same.py dir main.py hap : does today's code make the same picture as the HAP? (HAP Q is lossy, so compare the encoded result)
import sys,subprocess,numpy as np,os
d,m,h=sys.argv[1:4]; out=os.path.abspath('loop_v60b/tmp/same.mov'); py=sys.executable; N=2640*960*3
for a in (0,1000,2600):
    r=subprocess.run([py,'scripts/'+m,'video',str(a),str(a+6),out,'-c:v','hap','-format','hap_q','-chunks','8'],cwd=d,capture_output=True,text=True)
    if r.returncode: print(r.stderr[-400:]); break
    g=lambda p,s:np.frombuffer(subprocess.run(['ffmpeg','-v','error','-ss',repr(s/60),'-i',p,'-frames:v','6','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout,np.uint8).astype(int)
    x=g(out,0); y=g(h,a-.25 if a else 0); k=min(len(x),len(y)); e=np.abs(x[:k]-y[:k]); print(d,a,'frames',len(x)/N,len(y)/N,'max diff',e.max(),'mean',e.mean())
os.remove(out)

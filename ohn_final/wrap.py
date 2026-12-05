import sys,subprocess,numpy as np
f=sys.argv[1]; W,H=1320,480; n=W*H*3
p=subprocess.Popen(['ffmpeg','-v','error','-i',f,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
first=prev=None; st=[]
while True:
    b=p.stdout.read(n)
    if len(b)<n: break
    d=np.frombuffer(b,np.uint8).astype(np.int16)
    if first is None: first=d
    else: st.append(np.abs(d-prev).mean())
    prev=d
st=np.array(st); w=np.abs(prev-first).mean(); m=np.median(st)
print(f, 'frames',len(st)+1,'wrap',round(w,3),'med',round(m,3),'ratio',round(w/m,2),'max',round(st.max(),3),'at',int(st.argmax()))

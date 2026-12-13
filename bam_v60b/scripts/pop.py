import subprocess,numpy as np,sys,torch,torch.nn.functional as F
p=sys.argv[1]; w,h=2640,960; r=subprocess.Popen(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE); pv=f0=None; st=[]
s=lambda a,b:F.avg_pool2d((a-b).abs().mean(0)[None],240)[0].flatten().cpu().numpy()
while True:
    b=r.stdout.read(w*h*3)
    if len(b)<w*h*3: break
    x=torch.frombuffer(bytearray(b),dtype=torch.uint8).cuda().view(h,w,3).permute(2,0,1).float()
    if pv is None: f0=x
    else: st.append(s(x,pv))
    pv=x
st.append(s(f0,pv)); al=np.array(st); np.save('tmp/tiles.npy',al); m=len(al)
loc=np.stack([np.median(al[np.arange(i-8,i+9)%m],0) for i in range(m)]); bad=al>1.6*loc+.12
for t in np.nonzero(bad.any(0))[0]:
    i=np.nonzero(bad[:,t])[0]; print('tile',t%11*240,t//11*240,'n',len(i),'first',i[:12],'val',al[i[:8],t].round(2),'loc',loc[i[:8],t].round(2))

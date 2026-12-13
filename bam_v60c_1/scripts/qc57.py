# every decoded frame: pops (whole frame + 12x4 tiles), seam, 3 s visibility at all offsets
import subprocess,numpy as np,sys,cv2,torch,torch.nn.functional as F
p=sys.argv[1]; w,h=int(sys.argv[2]),int(sys.argv[3]); r=subprocess.Popen(['ffmpeg','-v','error','-i',p,'-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
L=torch.tensor([.299,.587,.114],device='cuda')[:,None,None]; th=[];st=[];pv=f0=None; ts=h//4
def step(a,b): d=(a-b).abs().mean(0); return [d.mean().item()]+F.avg_pool2d(d[None],ts)[0].flatten().tolist()
while True:
    b=r.stdout.read(w*h*3)
    if len(b)<w*h*3: break
    x=torch.frombuffer(bytearray(b),dtype=torch.uint8).cuda().view(h,w,3).permute(2,0,1).float()
    th.append(F.interpolate((x*L).sum(0)[None,None],size=(160,440),mode='area')[0,0]); 
    if pv is None: f0=x
    else: st.append(step(x,pv))
    pv=x
n=len(th); sw=np.array(step(f0,pv)); st=np.array(st); g=st[:,0]
print('frames',n,'| step median %.4f max %.4f'%(np.median(g),g.max()),'| seam %.4f'%sw[0],'ratio to median %.2f, to neighbours %.2f'%(sw[0]/np.median(g),sw[0]/np.r_[g[-6:],g[:6]].mean()))
al=np.vstack([st,sw]); m=len(al); loc=np.stack([np.median(al[np.arange(i-8,i+9)%m],0) for i in range(m)]); bad=al>1.6*loc+.12
print('pops whole-frame',int((al[:,0]>1.5*loc[:,0]+.02).sum()),'| pops in any tile',int(bad[:,1:].any(1).sum()),np.nonzero(bad[:,1:].any(1))[0][:20],'| worst tile ratio %.2f'%((al[:,1:]+.05)/(loc[:,1:]+.05)).max(),'| seam tile ratio max %.2f'%((sw[1:]+.05)/(loc[-1,1:]+.05)).max())
v=np.array([((th[(i+180)%n]-th[i]).abs()>8).float().mean().item() for i in range(n)]); print('3 s change (440x160, luma>8/255), all %d offsets: mean %.1f%% min %.1f%% (frame %d) max %.1f%%'%(n,v.mean()*100,v.min()*100,v.argmin(),v.max()*100))

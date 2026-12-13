# preview source only: light recursive grain smoothing carried round the loop; its strength fades to zero at the loop point so first and last frames are the untouched picture
import sys,subprocess,math,numpy as np,torch
a,b,smax,hold,ramp=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); S=1320*480*3//2; N=3808
r=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',a,'-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=subprocess.PIPE).stdout
w=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-color_range','tv','-s','1320x480','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-qp','0',b],stdin=subprocess.PIPE)
V=np.empty((N,S),np.uint8)
for t in range(N): V[t]=np.frombuffer(r.read(S),np.uint8)
g=np.array([np.abs(V[(t+1)%N][::7].astype(np.int16)-V[t][::7]).mean() for t in range(N)]); k=np.convolve(np.r_[g[-6:],g,g[:6]],np.ones(13)/13,'valid'); t0=int(sys.argv[6]) if len(sys.argv)>6 else (int(k.argmax())+1)%N
print('preview starts at loop frame',t0,'step there %.4f, loop median %.4f'%(k[t0-1],np.median(g))); y=None
for t in range(N):
    x=torch.from_numpy(V[(t+t0)%N]).float(); m=min(1,max(0,(min(t,N-1-t)-hold)/ramp)); s=smax*m*m*(3-2*m)
    if s<.02 or y is None: y=x
    else: G=math.log(.25)/math.log(1-s/255-1e-5); d=y-x; y=x+d*torch.exp(G*torch.log1p(-d.abs()/255.5))
    w.stdin.write(y.round().clamp(0,255).byte().numpy().tobytes())
w.stdin.close(); w.wait()

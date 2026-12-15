# preview source only: average neighbouring frames around the whole loop (removes dither grain that costs bitrate); fades out to nothing at the loop point
import sys,subprocess,numpy as np,torch
a,b,smax,ramp,hold=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); S=1320*480*3//2; N=3808
r=subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',a,'-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=subprocess.PIPE); V=np.empty((N,S),np.uint8)
for i in range(N): V[i]=np.frombuffer(r.stdout.read(S),np.uint8)
V=torch.from_numpy(V); w=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-color_range','tv','-s','1320x480','-r','60','-i','-','-c:v','libx264','-preset','ultrafast','-qp','0',b],stdin=subprocess.PIPE)
for t in range(N):
    d=min(t,N-1-t); s=smax*min(1,max(0,(d-hold)/ramp)); R=int(np.ceil(2.5*s))
    if R==0: o=V[t]
    else:
        k=np.exp(-.5*(np.arange(-R,R+1)/s)**2); k/=k.sum(); f=torch.zeros(S)
        for j,c in zip(range(-R,R+1),k): f.add_(V[(t+j)%N].float(),alpha=float(c))
        o=f.round_().clamp_(0,255).byte()
    w.stdin.write(o.numpy().tobytes())
w.stdin.close(); w.wait()

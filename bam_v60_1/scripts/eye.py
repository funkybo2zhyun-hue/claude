# what does the eye catch? total travel map over 3 s windows: per block, how far painted edges move (Farneback at 660x240), light change removed
import sys,subprocess,numpy as np,cv2
mov,out=sys.argv[1],sys.argv[2]; w,h=660,240; st=15
r=subprocess.run(['ffmpeg','-v','error','-i',mov,'-vf',f'select=not(mod(n\\,{st})),scale={w}:{h}:flags=area','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE).stdout
V=np.frombuffer(r,np.uint8).reshape(-1,h,w,3); n=len(V); g=lambda i:cv2.cvtColor(V[i%n],cv2.COLOR_RGB2GRAY).astype(np.float32)
hp=lambda a:a-cv2.GaussianBlur(a,(0,0),6); S=np.zeros((h,w),np.float32)
for i in range(0,n,4): a,b=g(i),g(i+12); a=hp(a/(cv2.GaussianBlur(a,(0,0),12)+6)*90); b=hp(b/(cv2.GaussianBlur(b,(0,0),12)+6)*90); S+=cv2.GaussianBlur(np.abs(a-b),(0,0),2)
S/=len(range(0,n,4)); m=V.mean(0).mean(-1,keepdims=True)*.5; H=cv2.applyColorMap(np.clip(S*10,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)[...,::-1]; o=np.clip(m+H*.8,0,255).astype(np.uint8)
cv2.imwrite(out,cv2.resize(o,(1320,480))[...,::-1]); print('shape change > 6: %.1f%% of screen; L %.1f M %.1f R %.1f'%tuple(100*(q>6).mean() for q in (S,S[:,:280],S[:,280:380],S[:,380:])))

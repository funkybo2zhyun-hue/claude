# eyer.py main.py out.png : same measure as eye.py, straight from the renderer (3 s pairs, every second)
import sys; M_,OUT=sys.argv[1:3]; sys.argv=['x','none']; exec(open('scripts/'+M_,encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
w,h=660,240; ts=list(range(0,N-30,60)); V=np.stack([cv2.resize(u8(frame(t)),(w,h),interpolation=cv2.INTER_AREA) for t in ts]); n=len(V); g=lambda i:cv2.cvtColor(V[i%n],cv2.COLOR_RGB2GRAY).astype(np.float32)
hp=lambda a:a-cv2.GaussianBlur(a,(0,0),6); S=np.zeros((h,w),np.float32)
for i in range(n): a,b=g(i),g(i+3); a=hp(a/(cv2.GaussianBlur(a,(0,0),12)+6)*90); b=hp(b/(cv2.GaussianBlur(b,(0,0),12)+6)*90); S+=cv2.GaussianBlur(np.abs(a-b),(0,0),2)/n
m=V.mean(0).mean(-1,keepdims=True)*.5; H_=cv2.applyColorMap(np.clip(S*10,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)[...,::-1]; cv2.imwrite(OUT,cv2.resize(np.clip(m+H_*.8,0,255).astype(np.uint8),(1320,480))[...,::-1])
print('shape change > 6: %.1f%%; L %.1f M %.1f R %.1f'%tuple(100*(q>6).mean() for q in (S,S[:,:280],S[:,280:380],S[:,380:])))

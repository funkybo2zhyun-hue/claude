# samecheck.py old.mov new.mov out.png : every 8th frame of two renders, mean / max difference per pixel; only the places that were meant to change may light up
import sys,subprocess,numpy as np,cv2
def rd(p): return subprocess.Popen(['ffmpeg','-v','error','-i',p,'-vf','select=not(mod(n\\,8))','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE).stdout
a,b=rd(sys.argv[1]),rd(sys.argv[2]); S=2640*960*3; m=np.zeros((960,2640),np.uint8); n=0
while True:
    x,y=a.read(S),b.read(S)
    if len(x)<S or len(y)<S: break
    m=np.maximum(m,cv2.absdiff(np.frombuffer(x,np.uint8).reshape(960,2640,3),np.frombuffer(y,np.uint8).reshape(960,2640,3)).max(-1)); n+=1
print('frames compared',n)
for q in sys.argv[4:]: k,x0,y0,x1,y1=q.split(','); v=m[int(y0):int(y1),int(x0):int(x1)]; print('%-12s max difference %d, mean of max %.2f'%(k,v.max(),v.mean()))
cv2.imwrite(sys.argv[3],cv2.resize(np.clip(m.astype(np.float32)*8,0,255).astype(np.uint8),(1320,480),interpolation=3))

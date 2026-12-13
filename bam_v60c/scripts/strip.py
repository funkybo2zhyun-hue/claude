# strip.py mov x0 y0 x1 y1 scale out f0 step n : the same crop at several moments
import sys,subprocess,numpy as np,cv2
m=sys.argv[1]; x0,y0,x1,y1=map(int,sys.argv[2:6]); s=float(sys.argv[6]); o=sys.argv[7]; a,st,n=map(int,sys.argv[8:11]); w,h=x1-x0,y1-y0; v=[]
for i in range(n):
    r=subprocess.run(['ffmpeg','-v','error','-ss','%.4f'%((a+i*st)/60),'-i',m,'-frames:v','1','-vf',f'crop={w}:{h}:{x0}:{y0}','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE).stdout; v.append(cv2.resize(np.frombuffer(r,np.uint8).reshape(h,w,3),None,fx=s,fy=s))
cv2.imwrite(o,np.hstack(v))

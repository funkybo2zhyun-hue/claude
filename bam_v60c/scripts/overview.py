# overview.py mov out n : the whole loop from start to end as n evenly spaced frames, 3 across
import sys,subprocess,numpy as np,cv2
m,o,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); v=[]
for i in range(n):
    r=subprocess.run(['ffmpeg','-v','error','-ss','%.4f'%(i*3808/n/60),'-i',m,'-frames:v','1','-vf','scale=880:320:flags=area','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE).stdout
    a=np.frombuffer(r,np.uint8).reshape(320,880,3).copy(); cv2.putText(a,'%.0fs'%(i*3808/n/60),(8,26),0,.8,(255,255,255),2); v.append(a)
cv2.imwrite(o,np.vstack([np.hstack(v[i:i+3]) for i in range(0,n,3)]))

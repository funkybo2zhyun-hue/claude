import sys,numpy as np,cv2
sys.path.insert(0,'scripts'); a_=sys.argv[1:]; sys.argv=['x']
import v2_render as R
t1=int(a_[0]); x0,y0,x1,y1=[int(v) for v in a_[1:5]]; sc=float(a_[5]); out=a_[6]
fs=[R.render(0),R.render(t1)]
c=[cv2.cvtColor(f[y0:y1,x0:x1],cv2.COLOR_RGB2BGR) for f in fs]
cv2.imwrite(out,cv2.resize(np.hstack(c),None,fx=sc,fy=sc,interpolation=cv2.INTER_NEAREST))

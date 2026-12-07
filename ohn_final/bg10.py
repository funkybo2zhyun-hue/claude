import numpy as np, cv2
from kit import circle_mask
def wall_mask(H,W,sc):
    yy=np.mgrid[0:H,0:W][0]
    m=np.clip((690*sc-yy)/(3*sc),0,1).astype(np.float32)
    g=np.maximum.reduce([circle_mask(H,W,(679,449),324,sc,3),circle_mask(H,W,(1329,561),163,sc,3),circle_mask(H,W,(2005,483),288,sc,3)])
    r=np.zeros((H,W),np.uint8)
    for x0,y0,x1,y1 in [(420,630,940,700),(1190,640,1470,700),(1760,630,2260,700),(1030,662,1088,700),(1580,662,1638,700)]:
        cv2.rectangle(r,(int(x0*sc),int(y0*sc)),(int(x1*sc),int(y1*sc)),255,-1)
    r=cv2.GaussianBlur(r.astype(np.float32)/255,(0,0),2*sc)
    return (m*(1-g)*(1-r)).astype(np.float32)
def load_bg(path,H,W,sc,gain=0.62,blur=5):
    b=cv2.imread(path)[...,::-1].astype(np.float32)/255
    b=cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC)
    b=cv2.GaussianBlur(b,(0,0),blur*sc)
    return np.clip(b*gain,0,1)

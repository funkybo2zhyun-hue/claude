import cv2,numpy as np,sys
def z(p,x0,y0,x1,y1,s,g=1.,st=50):
    a=cv2.resize(cv2.imread(p)[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC).astype(np.float32)/255; a=(a**(1/g)*255).clip(0,255).astype(np.uint8).copy()
    for x in range(x0+(-x0)%st,x1,st): X=int((x-x0)*s); cv2.line(a,(X,0),(X,10),(0,255,0),1); cv2.putText(a,str(x),(X+2,12),0,.42,(0,255,0),1)
    for y in range(y0+(-y0)%st,y1,st): Y=int((y-y0)*s); cv2.line(a,(0,Y),(10,Y),(0,255,0),1); cv2.putText(a,str(y),(12,Y+4),0,.42,(0,255,0),1)
    return a
if __name__=='__main__':
    p,o=sys.argv[1:3]; b=[int(v) for v in sys.argv[3:7]]; cv2.imwrite(o,z(p,*b,float(sys.argv[7]),float(sys.argv[8]) if len(sys.argv)>8 else 1.,int(sys.argv[9]) if len(sys.argv)>9 else 50))

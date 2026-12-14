# trip.py x0 y0 x1 y1 scale gamma out t.. : crop of stills tmp/fNNNN.png side by side
import cv2,numpy as np,sys
x0,y0,x1,y1=map(int,sys.argv[1:5]); s,g=map(float,sys.argv[5:7]); cv2.imwrite(sys.argv[7],np.hstack([((cv2.resize(cv2.imread('tmp/f%04d.png'%int(t))[y0:y1,x0:x1],None,fx=s,fy=s,interpolation=2)/255.).clip(0,1)**g*255).astype(np.uint8) for t in sys.argv[8:]]))

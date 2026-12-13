# top.py still.png out : the first 40 rows, brightened, in four strips
import cv2,numpy as np,sys
q=cv2.imread(sys.argv[1]); q=((q/255.)**.7*255).astype(np.uint8); cv2.imwrite(sys.argv[2],np.vstack([cv2.resize(q[:44,x:x+660],None,fx=3,fy=3,interpolation=0) for x in (0,660,1320,1980)]))

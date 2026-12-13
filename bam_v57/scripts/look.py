import cv2,numpy as np,sys
ts=[int(x) for x in sys.argv[1:]]; r=[cv2.imread('../loop_v56/out/still_2100.png')]+[cv2.imread('tmp/f%04d.png'%t) for t in ts]
cv2.imwrite('tmp/c.png',np.hstack([x[380:,1400:2000] for x in r])); cv2.imwrite('tmp/d.png',np.hstack([x[380:,380:1180] for x in r[1:4]]))
cv2.imwrite('tmp/s.png',np.vstack([np.hstack([cv2.resize(x,(880,320),interpolation=3) for x in r[i:i+2]]) for i in (0,2)]))

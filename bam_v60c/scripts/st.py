import cv2,numpy as np,sys
# top row of each test: last 4 thumbs density
r=[]
for n in sys.argv[2:]:
    a=cv2.imread(f'tmp/g_{n}.png'); h,w=a.shape[:2]; a=a[:h//2]; r.append(a[:,w//8*3:w//8*8])
cv2.imwrite(sys.argv[1],cv2.resize(np.vstack(r),None,fx=.8,fy=.8,interpolation=3))

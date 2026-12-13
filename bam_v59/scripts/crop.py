import sys; ARG=sys.argv; BOX=list(map(int,ARG[2].split(','))); TS=list(map(int,ARG[3:])); sys.argv=['x','none']
exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
x0,y0,x1,y1=BOX; cv2.imwrite(ARG[1],np.hstack([u8(frame(t))[y0:y1,x0:x1,::-1] for t in TS]))

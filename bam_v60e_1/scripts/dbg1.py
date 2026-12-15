import sys; ARGS=sys.argv[1:]; sys.argv=['x','none']; exec(open('scripts/main1.py',encoding='utf8').read())
rows=[]
for s in ARGS:
    t,x0,y0=map(int,s.split(',')); bx=(slice(y0,y0+48),slice(x0,x0+64)); f=u8(frame(t)); t8=lambda q:(np.clip(q,0,1)*255).astype(np.uint8)
    rows.append(np.hstack([cv2.resize(q,None,fx=9,fy=9,interpolation=0) for q in (t8(I[bx]),t8(base[bx]),np.repeat(t8(D['WA'][bx])[...,None],3,2),f[bx])]))
cv2.imwrite('tmp/dbg.png',np.vstack(rows)[...,::-1])

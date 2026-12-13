import sys
f=sys.argv[1]; s=open(f,encoding='utf8').read()
a=s.index("        M_=cv2.getPerspectiveTransform"); b=s.index("    c=cv2.GaussianBlur(c,(0,0),.8)")
s=s[:a]+'''        qx0,qy0=np.maximum(np.floor(p.min(0)).astype(int)-3,0); qx1,qy1=np.minimum(np.ceil(p.max(0)).astype(int)+4,Z); pp=p-np.float32([qx0,qy0]); sz=(int(qx1-qx0),int(qy1-qy0))
        if sz[0]<2 or sz[1]<2: continue
        M_=cv2.getPerspectiveTransform(np.float32([(ta,-.5),(tb,-.5),(tb,th_-.5),(ta,th_-.5)]),pp); o=cv2.warpPerspective(tx,M_,sz,flags=cv2.INTER_LINEAR)
        m=np.zeros(sz[::-1],np.uint8); d=e/(np.hypot(*e)+1e-6)*.6; cv2.fillConvexPoly(m,np.round((pp+np.float32([-d,d,d,-d]))*16).astype(np.int32),255,cv2.LINE_8,4); m=(m>0)[...,None]
        o[...,:3]*=sh; v_=c[qy0:qy1,qx0:qx1]; c[qy0:qy1,qx0:qx1]=np.where(m&(o[...,3:]>0),o+v_*(1-o[...,3:]),v_)
'''+s[b:]
open(f,'w',encoding='utf8').write(s)

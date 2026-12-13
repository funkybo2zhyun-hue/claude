import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
r=[]
for t in (1230,):
    a=u8(frame(t,False)); b=u8(frame(t)); m=(A.last.clamp(0,1)*255).byte().cpu().numpy(); M=np.zeros((960,2640),np.uint8); h,w=m.shape[-2:]; m=m.reshape(h,w); print(A.cx0,getattr(A,'cy0',None),m.shape)
    y0=getattr(A,'cy0',0) or 0; M[y0:y0+h,A.cx0:A.cx0+w]=m[:960-y0,:2640-A.cx0]
    r.append(np.hstack([a[480:960,1540:1900],b[480:960,1540:1900],np.repeat(M[480:960,1540:1900,None],3,2)]))
cv2.imwrite('tmp/cmp.png',np.vstack(r)[...,::-1])

# visibility + steam extent straight from the renderer (no codec)
import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
th={};cut=[];ex=[];ro=[]
for t in range(0,N,20):
    o=u8(frame(t)); th[t]=cv2.resize(o,(440,160),interpolation=cv2.INTER_AREA).astype(np.float32)@np.array([.299,.587,.114],np.float32)
    cut.append(A.raw[60:500,:1564-A.cx0].max().item())
    a=A.last; c=torch.nonzero((a>.02).any(0)); ex.append(A.cx0+c.min().item()); r=torch.nonzero((a>.15).any(1)); ro.append(A.cy0+r.min().item()); c=torch.nonzero((B_.last>.02).any(0)); ex[-1]=(ex[-1],B_.cx0+c.max().item())
ts=sorted(th); n=len(ts); H_=np.zeros((160,440))
for k in (6,8,10):
    r=[]
    for i in range(n): d=np.abs(th[ts[(i+9)%n]]-th[ts[i]])>k; r.append(d.mean()); H_+=d*(k==8)
    print('luma>%d 3s change mean %.3f min %.3f max %.3f'%(k,np.mean(r),np.min(r),np.max(r)))
ex=np.array(ex); print('right steam left edge min x %d'%ex[:,0].min(),'| left steam right edge max x %d'%ex[:,1].max(),'| right steam top y median %d min %d'%(np.median(ro),min(ro)))
print('unmasked steam left of x1564: max alpha %.2f, frames over .15: %.0f%%'%(max(cut),100*np.mean(np.array(cut)>.15)))
cv2.imwrite('tmp/heat.png',cv2.resize((H_/H_.max()*255).astype(np.uint8),(1320,480)))

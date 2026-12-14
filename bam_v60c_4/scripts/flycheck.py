# flycheck.py main34.py out.png : draws every sheet alone, frame by frame, and tests its real outline against sign lettering, sign panels and the middle panel
import sys,glob; M_,OUT=sys.argv[1:3]; sys.argv=['x','none']; exec(open('scripts/'+M_,encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
KD=glob.glob('keep/masks_*')[0]; rdm=lambda p:T(cv2.imdecode(np.fromfile(p,np.uint8),0)/255.)
LE={os.path.basename(p)[:-12]:(F.max_pool2d(rdm(p)[None,None],17,1,8)[0,0]>.3) for p in glob.glob(KD+'/*_letters.png')}; FC={os.path.basename(p)[:-9]:rdm(p)>.5 for p in glob.glob(KD+'/*_face.png')}
for k,v_ in globals().get('XSIGN',{}).items(): LE[k]=FC[k]=T(pm(poly(*v_)))>.5
mid=torch.zeros((H,W),dtype=torch.bool,device=dev); mid[:,1120:1520]=1; bad={}; vis=np.zeros(N,int); bg=cv2.imread('tmp/base60.png').astype(np.float32); cols=[(80,255,255),(255,160,80),(120,255,120),(200,120,255)]; bg=bg*.8+20
for k,m in LE.items(): bg[(m.cpu().numpy())]+=np.float32([0,0,70])
bg=bg.clip(0,255).astype(np.uint8).copy()
for j,f_ in enumerate(FLY):
    on=0
    for t in range(f_.i0+3,int(f_.t1)-2,3):
        z=torch.ones((3,H,W),device=dev); f_.draw(z,t%N); a=(z-1).abs().max(0)[0]>.02
        if not a.any(): continue
        on+=3; vis[[t%N,(t+1)%N,(t+2)%N]]+=1
        for nm,D_ in (('letters',LE),('panel',FC),('mid',{'mid':mid})):
            for k,m in D_.items():
                c=int((a&m).sum())
                if c>3: b=bad.setdefault((j,nm,k),[t,t,0]); b[1]=t; b[2]=max(b[2],c)
        if t%60<3:
            cs,_=cv2.findContours(a.cpu().numpy().astype(np.uint8),0,2); cv2.drawContours(bg,cs,-1,cols[j%4],2); x,y=f_.pos(t); cv2.putText(bg,'%d'%(t//60),(int(x)-12,int(y)+6),0,.7,cols[j%4],2)
    print('sheet',j,'on screen %.1f s'%(on/60))
for k,v in sorted(bad.items()): print('HIT' if k[1]!='panel' else 'panel edge',k,'frames',v[0]%N,'-',v[1]%N,'max px',v[2])
print('letters/mid hits:',sum(k[1]!='panel' for k in bad),'| no sheet on screen: %.1f s'%((vis==0).sum()/60)); cv2.imwrite(OUT,cv2.resize(bg.clip(0,255).astype(np.uint8),(1980,720),interpolation=3))

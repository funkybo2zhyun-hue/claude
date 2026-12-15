
# sign panel itself vs the wall it lights: mean luma over the loop, light only (no steam)
import glob
KD=glob.glob('keep/masks_*')[0]; rdm=lambda p:T(cv2.imdecode(np.fromfile(p,np.uint8),0)/255.)
LETTER=globals().get('LETTERS',['noraebang','hof','uridulieseo']); FM={}; allf=sum(rdm(p) for p in glob.glob(KD+'/*_face.png')).clamp(0,1)
BIGS=globals().get('BIGS',['nogari','jamkkan','bammudae'])
dl=lambda m,k:F.max_pool2d(m[None,None],2*k+1,1,k)[0,0]
for p in sorted(glob.glob(KD+'/*_face.png')):
    k=os.path.basename(p)[:-9]; m=rdm(p)
    if k in LETTER: FM['letters '+k]=rdm(p.replace('_face','_letters'))*(rdm(p.replace('_face','_letters'))>.5); FM['board   '+k]=m*(1-dl(rdm(p.replace('_face','_letters')),6)).clamp(0,1)
    else: FM['face    '+k]=m
    if k in BIGS: FM['wall    '+k]=((dl(dl(m,45),45)-dl(m,22)).clamp(0,1)*(1-allf))
for k,v_ in globals().get('EXTRA',{}).items(): FM['result  '+k]=T(pm(poly(*v_)))*(1-allf)
FLQ_={k:[] for k in FM}; TS=range(0,N,16)
for t in TS:
    y=(frame(t,False)*W8*255).sum(0)
    for k,m in FM.items(): FLQ_[k].append(((y*m).sum()/m.sum()).item())
out=[]
for k,a in FLQ_.items(): a=np.array(a); out.append('%-22s mean %3.0f/255  peak-to-peak %5.1f%%'%(k,a.mean(),np.ptp(a)/a.mean()*100)); print(out[-1])
open('tmp/faces.txt','w',encoding='utf8').write('\n'.join(out)+'\n')

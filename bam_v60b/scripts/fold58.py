# every frame: steam mask extent vs the folds, and the strongest steam ever laid over each sign's lettering area
import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
BOX={'을지로3가':(1574,445,1666,550),'밤무대':(1580,50,1766,388),'먹태':(2036,430,2136,520),'을지노가리':(529,202,784,446),'노래방':(862,410,910,600),'골뱅이':(905,715,955,852)}
GB=T(pm(poly((1843,725),(2017,648),(2017,705),(1843,778)))>.5)
mx={k:0. for k in BOX}; lo=[];hi=[];cm=[];top=[]; f=lambda a,th:torch.nonzero((a>th).any(0))
for t in range(N):
    frame(t); lo.append(min(s.cx0+f(s.last,.01).min().item() for s in (A,A2))); hi.append(B_.cx0+f(B_.last,.01).max().item()); top.append(B_.cy0+torch.nonzero((B_.last>.01).any(1)).min().item()); c=f(C_.last,.01); cm.append(C_.cx0+c.max().item() if c.numel() else 0)
    T_=torch.ones((H,W),device=dev)
    for s in (A,A2,B_): T_[s.cy0:s.cy1,s.cx0:s.cx1]*=1-s.last
    mx["경북식당"]=max(mx.get("경북식당",0.),((1-T_)*GB).max().item())
    for k,(x0,y0,x1,y1) in BOX.items(): mx[k]=max(mx[k],1-T_[y0:y1,x0:x1].min().item())
print('all %d frames, steam alpha>1%%: right plume left edge min x=%d (fold 1520) | left steam right edge max x=%d, top y=%d (fold 1120) | far-alley steam max x=%d'%(N,min(lo),max(hi),min(top),max(cm)))
print('strongest steam opacity over lettering:',' '.join('%s %.0f%%'%(k,100*v) for k,v in mx.items()))

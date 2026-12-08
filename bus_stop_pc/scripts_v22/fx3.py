import cv2,numpy as np
from fx2 import BEAT
T=1904/30
def _cut(P,rect,thr,sat_warm=False):
    x0,y0,x1,y1=rect; sub=P[y0:y1,x0:x1]; g=sub.max(2)
    m=(g>thr).astype(np.float32)
    if sat_warm: m*=((sub[...,2]-sub[...,0])>0.08)
    return m
def setup(P,cfg,seed=1):
    rng=np.random.default_rng(seed); H,W=P.shape[:2]; E=[]
    cfg2=[]
    for e in cfg:      # 'cells': split a lit area into its own window panes / sign panels, each its own element
        if e['kind']!='cells': cfg2.append(e); continue
        x0,y0,x1,y1=e['rect']; g=cv2.GaussianBlur(P[y0:y1,x0:x1],(0,0),1).max(2)
        m=(g>e.get('thr',0.45)).astype(np.uint8)
        seed=cv2.erode((g>e.get('seed',0.62)).astype(np.uint8),np.ones((3,3),np.uint8))     # bright cores = one per pane/panel
        ns,sl,sst,_=cv2.connectedComponentsWithStats(seed,8)
        _,pl=cv2.distanceTransformWithLabels(1-seed,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        ys_,xs_=np.where(seed>0); lut=np.zeros(pl.max()+1,np.int32); lut[pl[ys_,xs_]]=sl[ys_,xs_]
        lab=lut[pl]*m; n=ns; st=np.zeros((n,5),np.int64); st[:,4]=np.bincount(lab.ravel(),minlength=n)[:n]
        for i in range(1,n):
            if st[i,4]<e.get('amin',40): continue
            mm=np.zeros((H,W),np.float32); mm[y0:y1,x0:x1]=(lab==i)
            cfg2.append(dict(kind='window',mask=mm,feather=1.2,dep=e.get('dep',(0.06,0.14)),pers=e.get('pers',[16,32])))
    cfg=cfg2
    for e in cfg:
        d=dict(e); d['ph']=e.get('ph',rng.uniform(0,1)); d['per']=int(rng.choice(e.get('pers',[16,32])))
        d['dep']=rng.uniform(*e.get('dep',(0.15,0.3)))
        if e['kind']=='lamp':
            x,y,r=e['c']; rect=(max(x-r,0),max(y-r,0),min(x+r,W),min(y+r,H))
            core=np.zeros((H,W),np.float32); core[rect[1]:rect[3],rect[0]:rect[2]]=_cut(P,rect,e.get('thr',0.6))
            layer=P*core[...,None]
            bloom=sum(w*cv2.GaussianBlur(layer,(0,0),s) for s,w in [(4,1.6),(14,2.2),(40,3.0)])
            d['bloom']=bloom.astype(np.float32)
            cone=np.zeros((H,W),np.float32)
            if e.get('cone',0)>0:
                yy,xx=np.mgrid[0:H,0:W].astype(np.float32); dy=yy-y; L=e['cone']
                wdt=6+dy*0.42; cone=np.where((dy>0)&(dy<L),np.exp(-((xx-x)/np.maximum(wdt,1))**2)*(1-dy/L)**1.5,0).astype(np.float32)
                cone=cv2.GaussianBlur(cone,(0,0),3)
            d['cone']=cone[...,None]*np.array(e.get('col',(0.55,0.75,1.0)),np.float32)
            d['core']=core[...,None]
        elif e['kind'] in ('pool','box','window'):
            if 'mask' in e: m=e['mask']
            elif 'poly' in e:
                m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(e['poly'],np.int32)],1); m=m.astype(np.float32)
            else:
                m=np.zeros((H,W),np.float32); x0,y0,x1,y1=e['rect']; m[y0:y1,x0:x1]=_cut(P,e['rect'],e.get('thr',0.0),e.get('warm',False)) if e.get('thr') else 1
            if e.get('orange'):     # keep only saturated orange (heated bench cushions)
                hsv=cv2.cvtColor((P*255).astype(np.uint8),cv2.COLOR_BGR2HSV); m*=((hsv[...,0]<22)&(hsv[...,1]>150)&(hsv[...,2]>120)).astype(np.float32)
            d['m']=cv2.GaussianBlur(m,(0,0),e.get('feather',2.0))[...,None]
            d['ev']=sorted(rng.uniform(0,T,int(e.get('stutters',0))))
        elif e['kind']=='shimmer':   # wet-road reflection: horizontal ripple streaks drifting toward camera, own speed
            m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(e['poly'],np.int32)],1)
            m=cv2.GaussianBlur(m.astype(np.float32),(0,0),e.get('feather',8))
            lum=cv2.GaussianBlur(P.max(2),(0,0),2); m*=np.clip((lum-e.get('thr',0.25))/0.2,0,1)   # only where light is reflected
            d['m']=m[...,None]; Hn=256
            n=rng.standard_normal((Hn,W)).astype(np.float32)
            n=np.concatenate([n[-32:],n,n[:32]],0)
            n=cv2.GaussianBlur(n,(0,0),sigmaX=e.get('sx',14),sigmaY=e.get('sy',1.6))[32:32+Hn]     # periodic in y
            d['n']=n/(n.std()+1e-6); d['Hn']=Hn; d['k']=int(e.get('k',6))
        elif e['kind']=='sweep':     # passing car light reflected in a glass pane / on the road
            m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.array(e['poly'],np.int32)],1)
            d['m']=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)[...,None]
        sup=np.zeros((H,W),bool)
        for key in ('bloom','cone','core','m'):
            if key in d and isinstance(d[key],np.ndarray): sup|=np.abs(d[key]).max(2)>1e-3
        ys,xs=np.where(sup)
        if len(ys)==0: ys,xs=np.array([0,1]),np.array([0,1])
        y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; d['bb']=(y0,y1,x0,x1)
        for key in ('bloom','cone','core','m'):
            if key in d and isinstance(d[key],np.ndarray): d[key]=np.ascontiguousarray(d[key][y0:y1,x0:x1])
        if 'n' in d: d['n']=np.ascontiguousarray(d['n'][:,x0:x1])
        d['yoff']=y0
        E.append(d)
    return E
def breath(d,t):
    return np.sin(2*np.pi*((t/BEAT)/d['per']+d['ph']))
def apply(o,E,t):
    H,W=o.shape[:2]
    o=o.copy(); add=np.zeros_like(o); FB=[]
    for d in E:
        k=d['kind']; FB.append(1.0); y0,y1,x0,x1=d['bb']; O=o[y0:y1,x0:x1]; A=add[y0:y1,x0:x1]
        if 'link' in d:        # light spill that follows its source (lightbox -> pavement under it)
            b=1+(FB[d['link']]-1)*d.get('gain',0.8); FB[-1]=b; O*=(1+(b-1)*d['m']); continue
        if k=='lamp':
            b=1+d['dep']*breath(d,t); FB[-1]=b
            A+=d['bloom']*d.get('glow',0.35)*b+d['cone']*d.get('cone_op',0.10)*b
            O*=1+d['core']*0.08*(b-1)
        elif k in ('pool','window'):
            b=1+d['dep']*breath(d,t); FB[-1]=b; O*=(1+(b-1)*d['m'])
        elif k=='box':                # fluorescent lightbox: slow drift + rare stutter
            b=1+0.5*d['dep']*breath(d,t)
            for e0 in d['ev']:
                u=(t-e0)%T
                if u<0.55: b*=1-0.35*abs(np.sin(u*np.pi*7))*(1-u/0.55)
            FB[-1]=b; O*=(1+(b-1)*d['m'])
        elif k=='shimmer':
            off=d['k']*d['Hn']*t/T; ys=(np.arange(y0,y1,dtype=np.float32)*d.get('sc',0.5)-off)%d['Hn']   # slow drift, exact loop
            i0=np.floor(ys).astype(int); f=(ys-i0)[:,None]; nn=d['n'][i0%d['Hn']]*(1-f)+d['n'][(i0+1)%d['Hn']]*f
            O*=(1+d.get('amp',0.25)*np.clip(nn,-0.6,2.0)[...,None]*d['m'])
        elif k=='sweep':
            per=d['every']*BEAT; u=((t/per)+d['ph'])%1.0; dur=d['dur']/per
            if u<dur:
                f=u/dur; xa,xb=d['x']; x=xa+(xb-xa)*f
                XX=np.arange(x0,x1,dtype=np.float32)[None,:]
                dd=XX-x-(d.get('skew',0)*(np.arange(y0,y1,dtype=np.float32)[:,None]-d['y0']))
                band=np.exp(-(dd/d['w'])**2)+d.get('halo',0.0)*np.exp(-(dd/(d['w']*4))**2)
                env=np.sin(np.pi*f)**2
                A+=d['m']*band[...,None]*np.array(d.get('col',(0.75,0.85,1.0)),np.float32)*d['op']*env
    return 1-(1-np.clip(o,0,1))*(1-np.clip(add,0,1))

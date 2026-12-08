import cv2,numpy as np
T=1904/30
def bulbs(P,region,ks=5,thr=0.12,amax=14,seed=1,cr=(6,22),dr=(0.35,0.8),halo_k=5):
    """find small bright points; return list of (mask_layer_float, colour layer) per bulb packed"""
    g=P.mean(2)
    th=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((ks,ks),np.uint8))
    m=((th>thr)&(region>0)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m,8)
    rng=np.random.default_rng(seed)
    keep=[k for k in range(1,n) if st[k,4]<=amax]
    # per-bulb params: period (integer cycles), phase, depth
    cyc=rng.integers(cr[0],cr[1],n); ph=rng.uniform(0,2*np.pi,n); dep=rng.uniform(dr[0],dr[1],n)
    # size-driven: bigger bulbs breathe slower and deeper, tiny ones flicker quicker and shallower
    area=st[:,4].astype(np.float32); sz=np.clip((area-2)/10,0,1)
    cyc=np.maximum(cr[0],np.round(cyc*(1.25-0.5*sz))).astype(int); dep=np.clip(dep*(0.8+0.4*sz),0,0.95)
    idx=np.zeros(m.shape,np.int32); 
    for k in keep: idx[lab==k]=k
    halo=cv2.dilate(idx.astype(np.float32),np.ones((halo_k,halo_k),np.uint8)).astype(np.int32)
    halo[idx>0]=idx[idx>0]
    TH=np.zeros_like(P)
    hm=halo>0
    blur=cv2.GaussianBlur(P,(0,0),2.5)
    TH[hm]=np.clip(P[hm]-blur[hm]*0.6,0,1)
    return dict(idx=halo,cyc=cyc,ph=ph,dep=dep,TH=TH,n=len(keep))
def twinkle(out,B,t):
    w=2*np.pi*t/T
    k=B['idx']; v=np.zeros(len(B['cyc']),np.float32)
    v[:]=B['dep']*np.sin(B['cyc']*w+B['ph'])
    # slow, soft: gain in [1-dep, 1+dep*0.6]
    g=np.where(v<0,v,v*0.6); g[0]=0
    G=g[k][...,None]
    return np.clip(out+B['TH']*G,0,1)
def scroll(out,P,rect,cycles,t):
    x0,y0,x1,y1=rect; w=x1-x0
    s=(w*cycles*t/T)%w
    sub=P[y0:y1,x0:x1]
    xs=(np.arange(w)+s)%w
    i0=np.floor(xs).astype(int); f=(xs-i0)[None,:,None]; i1=(i0+1)%w
    sh=sub[:,i0]*(1-f)+sub[:,i1]*f
    # only move the lit LED dots; keep board frame: blend by brightness of either
    lit=np.clip((np.maximum(sub.max(2),sh.max(2))-0.25)/0.2,0,1)[...,None]
    o=out.copy(); o[y0:y1,x0:x1]=sub*(1-lit)+np.maximum(sh,sub.min(2,keepdims=True)*0+sub*0.25)*lit
    return o
def windows(P,region,num,seed,thr=0.45):
    rng=np.random.default_rng(seed)
    g=P.mean(2); lit=((g>thr)&(region>0)).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(lit,4)
    c=[k for k in range(1,n) if 12<=st[k,4]<=160]
    pick=rng.choice(c,min(num,len(c)),replace=False)
    W=[]
    for k in pick:
        x,y,w,h,a=st[k]; m=np.zeros(g.shape,np.float32); m[lab==k]=1; m=cv2.dilate(m,np.ones((3,3),np.uint8))
        x0,x1,y0,y1=max(x-2,0),x+w+2,max(y-2,0),y+h+2
        t_off=rng.uniform(0,T); dur=rng.uniform(8,20)
        W.append((x0,x1,y0,y1,m[y0:y1,x0:x1,None],t_off,dur))
    dark=cv2.GaussianBlur(P,(0,0),1)*0.25
    return dict(W=W,dark=dark)
def winfx(out,WS,t):
    o=out
    for x0,x1,y0,y1,m,t0,dur in WS['W']:
        u=(t-t0)%T
        a= np.clip(u/1.2,0,1)*np.clip((dur-u)/1.2,0,1) if u<dur else 0.0   # off-state for dur seconds, 1.2 s fades
        if a>0:
            o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-a*m)+WS['dark'][y0:y1,x0:x1]*a*m
    return o

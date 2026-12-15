# shared renderer for scenes 3 and 4: same light, wind, wire and paper code as v60 scenes 1 and 5; scene values live in scene.py / cfg.py / move.py
import sys; sys.path.insert(0,'scripts'); from scene import *
import json,glob,torch, torch.nn.functional as F, pickle, subprocess, os, math
dev='cuda'; N=3808; FPS=60; TAU=2*math.pi
D=pickle.load(open('tmp/layers.pkl','rb')); I=D['I'][...,::-1].copy(); base=D['base'][...,::-1].copy(); QW=D['Q']; R60=D['R']; SKY=D['SKY']; FIT=D['FIT'][...,::-1].copy()
lin=lambda a: np.where(a<=.04045,a/12.92,((np.maximum(a,0)+.055)/1.055)**2.4).astype(np.float32)
def tol(a): return torch.where(a<=.0031308,a*12.92,1.055*a.clamp(min=1e-6)**(1/2.4)-.055)
T=lambda a: torch.tensor(np.ascontiguousarray(a),dtype=torch.float32,device=dev)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); Q=lambda *p: pm(poly(*p)); LW=np.array([.2126,.7152,.0722],np.float32)
Il=lin(I); Bl=lin(base); lum=Il@LW; blum=base@LW
rs=np.random.RandomState(59)
def osc(t,terms): return sum(a*math.sin(TAU*c*t/N+p) for a,c,p in terms)
ss=lambda x: x*x*(3-2*x)
# ---------------------------------------------------------------- lights: every lamp breathes by itself, its spill follows
LT=[]        # name, source mask, spread(px), amp = +-share of the brightness you see, terms, hum
def soft(th,w=.12): return np.clip((lum-th)/w,0,1)
def add(name,m,spread,amp,main,hum=0.,big=None):
    p=(rs.rand()*TAU if big is None else big); q=rs.rand(2)*TAU
    LT.append((name,m.astype(np.float32),spread,amp,[(.80,main,p),(.16,{16:8,8:4,4:8}[main],q[0]),(.10,3,q[1])],hum))
exec(open('scripts/cfg.py',encoding='utf8').read())          # lamps, periods, pools
# every other bright box gets its own breath
occ=np.clip(sum(l[1] for l in LT),0,1) if LT else np.zeros((H,W),np.float32)
fm=((lum>FARL)&(occ<.2)&(SKY<.2)).astype(np.uint8); fm=cv2.morphologyEx(fm,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)); n,lb,sta,_=cv2.connectedComponentsWithStats(fm)
for j,i in enumerate(sorted([i for i in range(1,n) if sta[i,4]>60],key=lambda i:-sta[i,4])[:34]): add('far%d'%j,np.clip(cv2.GaussianBlur((lb==i).astype(np.float32),(0,0),1.2)*1.6,0,1),34 if sta[i,4]>1500 else 20,.24,[8,8,16,8][j%4],big=(j*.618%1)*TAU); CYC['far%d'%j]=([7,6,5,7][j%4],(j*.618)%1)
hs=lambda a: cv2.resize(a,(W//2,H//2),interpolation=cv2.INTER_AREA)
def bl(a,s): return cv2.GaussianBlur(a,(0,0),s)
E=[]; lh=hs(lum); cov=np.zeros((H//2,W//2),np.float32); SRC=[]
for n_,m,sp,*_ in LT:
    mh=hs(m); SRC.append(mh); cov=np.maximum(cov,mh); e=mh*lh; E.append(.55*bl(e,sp/2*.45)+.9*bl(e,sp/2)+1.0*bl(e,sp))
rest=lh*(1-cov); rest=.5*bl(rest,12)+.6*bl(rest,40)
day=hs(SKY); tot=np.sum(E,0)+rest+.012
M=np.stack([np.clip(np.maximum(e/tot*(1-day),s*.96),0,1) for e,s in zip(E,SRC)]); M=M/np.maximum(M.sum(0),1)
Mt=T(M).reshape(len(LT),-1); names=[l[0] for l in LT]; iF=names.index(TUBE) if TUBE else None; print('lights',len(LT))
_w0=np.clip((Il[...,0]-Il[...,2])/(Il[...,0]+.02)/.25,0,1)*np.clip((Il[...,0]-Il[...,1]*.98)/(.06*Il[...,0]+.004),0,1); _w0=np.maximum(_w0*.35,np.clip((lum-.34)/.24,0,1))*(1-SKY); _w0=cv2.GaussianBlur(_w0.astype(np.float32),(0,0),3)
EW=T((.60,1.34,1.80))[:,None,None]; EX=1+(EW-1)*T(_w0)[None]
def shade(img,G,ex=None): g=G.clamp(min=.02)**(EX if ex is None else ex); return img*g/(1+(g-1).clamp(min=0)*img.clamp(0,1))
glow=Il*np.clip((lum-.12)/.3,0,1)[...,None]; gh=hs(glow); LMt=T(.9*bl(gh,14)+1.3*bl(gh,38)+1.5*bl(gh,95)).permute(2,0,1)
class Crop:
    def __init__(s,a,c,pad=14):
        ys,xs=np.nonzero(a>.004); s.y0,s.y1=max(0,ys.min()-pad),min(H,ys.max()+pad+1); s.x0,s.x1=max(0,xs.min()-pad),min(W,xs.max()+pad+1)
        A=T(a[s.y0:s.y1,s.x0:s.x1]); C=T(c[s.y0:s.y1,s.x0:s.x1]).permute(2,0,1); s.P=torch.cat([C*A[None],A[None]])[None]
        s.h,s.w=s.P.shape[2:]; s.Y,s.X=torch.meshgrid(torch.arange(s.h,device=dev)+s.y0+0.,torch.arange(s.w,device=dev)+s.x0+0.,indexing='ij')
    def warp(s,sx,sy):
        g=torch.stack([(sx-s.x0)/(s.w-1)*2-1,(sy-s.y0)/(s.h-1)*2-1],-1)[None]; return F.grid_sample(s.P,g,mode='bicubic',padding_mode='border',align_corners=True)[0].clamp(0,1)
    def over(s,img,p,shade=None,occ=None):
        a=p[3:]; c=p[:3] if shade is None else p[:3]*shade
        if occ is not None: a=a*occ; c=c*occ
        v=img[:,s.y0:s.y1,s.x0:s.x1]; v.mul_(1-a).add_(c)
_a=D['WA'][...,None]; _pm=np.clip(Il-(1-_a)*Bl,0,None); _bb=np.clip((blum-.30)/.1,0,1)[...,None]; _c=np.where(_a>.02,np.minimum(_pm/np.maximum(_a,.02),1),Il); _k=np.clip((_a-.45)/.4,0,1); _c=np.minimum(_c,np.maximum(Il,.015))*(1-_k)+Il*_k; _c=Il*(1-_bb)+_c*_bb
WC=Crop(D['WA'],_c.astype(np.float32),pad=22); WR={}; _w=[];_f=[]; sl=(slice(WC.y0,WC.y1),slice(WC.x0,WC.x1))
for j,(k,(p,h,pp,cyc,r)) in enumerate(WIRES.items()):
    q,ln=QW[k]; ch=q[-1]-q[0]; nrm=np.array([-ch[1],ch[0]])/np.hypot(*ch); nrm=-nrm if nrm[1]<0 else nrm
    nrm=nrm*.75+np.array([.0,1])*.25 if abs(ch[0])>abs(ch[1])*.5 else np.array([1.,.0]); nrm/=np.hypot(*nrm)
    _w.append(1/(np.maximum(D['dist'][k][sl]-h*.7,0)+3.5)**2.2); _f.append(D['sp'][k][sl])
    WR[k]=dict(n=nrm,pp=pp,x=float(q[:,0].mean()),ln=ln)
_w=np.stack(_w); _w/=_w.sum(0); _f=np.stack(_f); WN=T(np.array([WR[k]['n'] for k in WIRES]))
WS1=T(_w*np.sin(np.pi*_f)); WS2=T(_w*np.sin(2*np.pi*_f)*np.minimum(1,1.))
def wire_d(k,t): return 0.
# a strand that ends on another strand follows it there, so joints never shear
KS=list(WIRES); HOST={}
for k in KS:
    for e,p in ((0,QW[k][0][0]),(1,QW[k][0][-1])):
        best=None
        for h_ in KS:
            if h_==k or (k,h_) in NOHOST: continue
            q=QW[h_][0]; d=np.hypot(*(q-p).T); i=d.argmin(); f=i/(len(q)-1); lim=WIRES[h_][1]+7
            if d[i]<lim and .04<f<.96 and (best is None or d[i]<best[0]): best=(d[i],h_,f)
        if best: HOST[(k,e)]=best[1:]
print('joints',{k:(v[0],round(v[1],2)) for k,v in HOST.items()})
FT=T(_f); WTt=T(_w); NN=np.array([WR[k]['n'] for k in KS]); DR=None
def ends_(g):
    E=np.zeros((len(KS),2,2))
    for _ in range(4):
        for (k,e),(h_,f) in HOST.items(): j=KS.index(h_); E[KS.index(k),e]=math.sin(math.pi*f)*g[j]*NN[j]+(1-f)*E[j,0]+f*E[j,1]
    return E
exec(open('scripts/light2.py',encoding='utf8').read()); exec(open('scripts/calm.py',encoding='utf8').read())
exec(open('scripts/cfg2.py',encoding='utf8').read()); setup_light(); setup_pools(); setup_calm(); setup_halo()
exec(open('scripts/sway.py',encoding='utf8').read())
for i,(k,r) in enumerate(WR.items()): r['ph']=((i*.37)%1-.5)*.8; r['slow']=.25+.5*min(1,max(0,(r['ln']-110)/230))
for a,b in RIDE: WR[a].update({q:WR[b][q] for q in ('slow','ph')}); WR[a]['x']=.5*(WR[a]['x']+WR[b]['x'])
def wire_d(k,t): r=WR[k]; return r['a']*sw(t,r['x'],r['slow'],r['ph'])
for k,r in WR.items(): r['a']=1.; d=[wire_d(k,t) for t in range(0,N,8)]; r['a']=r['pp']/(max(d)-min(d))
def wires(img,t):
    gn=np.array([wire_d(k,t) for k in KS]); g=T(gn); g2=T([.05*wire_d(k,t-60) for k in KS]); E=T(ends_(gn)); d=WS1*g[:,None,None]+WS2*g2[:,None,None]; o=[]
    for c in (0,1): o.append((d*WN[:,c,None,None]+WTt*((1-FT)*E[:,0,c,None,None]+FT*E[:,1,c,None,None])).sum(0))
    WC.over(img,WC.warp(WC.X-o[0],WC.Y-o[1]))
# fans
def mkfans(FAN):
    o=[]
    for cx,cy,rx,ry,n,p in FAN:
        x0,x1,y0,y1=int(cx-rx-2),int(cx+rx+3),max(0,int(cy-ry-2)),int(cy+ry+3); u=(xx[y0:y1,x0:x1]-cx)/rx; v=(yy[y0:y1,x0:x1]-cy)/ry; r=np.hypot(u,v); o.append((x0,x1,y0,y1,T(np.arctan2(v,u)),T(np.clip((.97-r)*9,0,1)*np.clip((r-.12)*8,0,1)),n,p))
    return o
def fans(img,t):
    for x0,x1,y0,y1,an,m,n,p in FA: b=.5+.5*torch.cos(3*an-TAU*3*n*t/N+p); b=b*b*(3-2*b); img[:,y0:y1,x0:x1]*=1+m*(.20-.48*b)
X_,Y_=xx[hy0:hy1,hx0:hx1]-vx,yy[hy0:hy1,hx0:hx1]-vy; rr=np.hypot(X_,Y_*1.15)+6; lr=np.log(rr)/math.log(2); th=np.arctan2(Y_,X_)/TAU+.5
HW,HH=512,512; r_=np.random.RandomState(12); hn=np.tile(r_.randn(HH,HW).astype(np.float32),(3,3)); hn=sum(a*(lambda n:n/n.std())(cv2.GaussianBlur(hn,(0,0),sigmaX=s*1.5,sigmaY=s)[HH:2*HH,HW:2*HW]) for s,a in ((40,1),(18,.5))); HNt=T(1/(1+np.exp(-hn*1.5)))[None,None]
HM=T(hazemask(X_,Y_,xx[hy0:hy1,hx0:hx1],yy[hy0:hy1,hx0:hx1])); lrT,thT=T(lr/4.),T(th)
hc=T(bl(gh,30)[hy0//2:hy1//2,hx0//2:hx1//2]).permute(2,0,1); hc=F.interpolate(hc[None],size=(hy1-hy0,hx1-hx0),mode='bilinear')[0]; hc=hc/(hc.mean()+.05)*.5
HP=F.pad(HNt,(0,1,0,1),mode='circular')
def haze(img,t,G):
    o=0
    for sgn,c,ph,w in ((1,5,0.,.6),(-1,3,.37,.4)):       # one sheet drifting toward us, a fainter one receding
        u=(thT+ph)%1.; v=(lrT-sgn*c*t/N+ph)%1.; o=o+w*F.grid_sample(HP,torch.stack([u*2-1,v*2-1],-1)[None],mode='bilinear',align_corners=True)[0,0]
    a=(HM*(.05+HZA*o)).clamp(0,.6); c=T(HZC)[:,None,None]*.55+hc*T(HZG)[:,None,None]; v=img[:,hy0:hy1,hx0:hx1]; v.mul_(1-a*.45).add_(c*a)
def rooms(img,t): pass
Bl=lin(base); base_t=T(Bl).permute(2,0,1)
def setup_paint():
    global SIGN,BA
    SIGN=np.zeros((H,W),np.float32)
    for q_ in glob.glob('keep/masks_*/*_face.png'): SIGN=np.maximum(SIGN,cv2.GaussianBlur(cv2.imdecode(np.fromfile(q_,np.uint8),0).astype(np.float32)/255,(0,0),8))
    p_=open('scripts/paint.py',encoding='utf8').read(); ns=globals(); exec(p_.split("SIGN=np.zeros")[0],ns); exec("class Paint"+p_.split("class Paint")[1].split("BA=((")[0],ns); BA=((.12,.11,.32),(.34,.12,.34),(.60,.13,.34))
tf=lambda a,b:(lambda h,X,Y:np.clip((b-h)/(b-a),0,1)**1.4*np.clip(h/.03,0,1))
setup_paint(); exec(open('scripts/move4e.py',encoding='utf8').read())
g_=torch.Generator(device=dev); g_.manual_seed(1); DITH=(torch.rand((1,H,W),generator=g_,device=dev)-.5)
def u8(x): return (x*255+.5+DITH*.6).clamp(0,255).byte().permute(1,2,0).contiguous().cpu().numpy()
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='still':
        import time
        for t in map(int,sys.argv[2:]):
            t0=time.time(); o=u8(frame(t)); print(t,time.time()-t0); cv2.imwrite(f'tmp/f{t:04d}.png',o[...,::-1])
    else:
        a,b,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        p=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-']+sys.argv[5:]+[out],stdin=subprocess.PIPE)
        st=[];pv=None;f0=None
        for t in range(a,b):
            o=u8(frame(t%N)); p.stdin.write(o.tobytes())
            h=torch.tensor(o,device=dev).float().permute(2,0,1)
            if pv is None: f0=h
            else:
                d=(h-pv).abs().mean(0); st.append([d.mean().item()]+F.avg_pool2d(d[None],(96,88))[0].flatten().tolist())
            pv=h
            if t%400==0: print(t,flush=True)
        p.stdin.close(); print('done',p.wait())
        d=(f0-pv).abs().mean(0); st.append([d.mean().item()]+F.avg_pool2d(d[None],(96,88))[0].flatten().tolist()); np.save('tmp/steps.npy',np.array(st,np.float32))

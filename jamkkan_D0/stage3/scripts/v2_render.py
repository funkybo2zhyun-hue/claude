# D0 loop v02 renderer: v01 layers + gust wind (simulated, periodic), bulb pendulum dynamics,
# plant sway, moving light pools, tank glints, B02 shy attempts, filament drift, far city life, clouds
import numpy as np,cv2,pickle,sys,math,subprocess
sys.path.insert(0,'scripts')
import v1_render as V
import v2_motion as M
T=V.T; FPS=60; TAU=2*np.pi; BAR=4*T/64.0; H,W=V.H,V.W; BL=V.BL
P2=pickle.load(open('stage3/prep2.pkl','rb'))
ANG=np.load('stage3/dyn_bulbs.npy')
CL=np.load('stage3/clouds.npz'); R1=CL['R1']; P1=int(CL['P1'])
# ---------- wind: strings from the simulated tables, bulbs from the pendulum simulation
def disp(k,x,t): return M.disp(k,x,(t%T)*M.SUB)
def angle(i,t): return float(ANG[i,int(round(t))%T])
V.disp=disp; V.angle=angle
# ---------- living filaments: slow drift, own integer cycles and phase
rs=np.random.default_rng(21)
DRK=[int(rs.integers(2,6)) for _ in BL]; DRP=[float(rs.uniform(0,TAU)) for _ in BL]
_bright1=V.bright
def bright(i,t): return _bright1(i,t)*(1+0.04*math.sin(TAU*DRK[i]*(t%T)/T+DRP[i]))
V.bright=bright
# ---------- B02: three shy attempts, bars 9-11 (unevenly spaced), then dark again
B02T=[(8.15*BAR,0.15*1.7),(9.0*BAR,0.30*1.7),(10.2*BAR,0.58*1.7)]   # levels relative to a typical lit bulb (donor B07 is dim, x1.7)
def b02_level(t):
    t=t%T; v=0.0
    for t0,a in B02T:
        u=t-t0
        if 0<=u<8: v+=a*(0.5-0.5*math.cos(math.pi*u/8))
        elif 8<=u<28: v+=a*(0.5+0.5*math.cos(math.pi*(u-8)/20))
    return v
B02=P2['B02']; k3=np.ones((3,3),np.uint8)
# donor light: keep it positive, and outside B02's own glass keep only the soft glow (no donor rim edges)
_l=np.maximum(B02['l'],0); _sp=V.PR['sprites'][2]; _A=np.zeros(_l.shape[:2],np.float32)
_ox,_oy=_sp['x0']-B02['x0'],_sp['y0']-B02['y0']; _h,_w=_sp['sp'].shape[:2]
_ys,_xs=max(0,_oy),max(0,_ox); _ye,_xe=min(_A.shape[0],_oy+_h),min(_A.shape[1],_ox+_w)
_A[_ys:_ye,_xs:_xe]=_sp['sp'][_ys-_oy:_ye-_oy,_xs-_ox:_xe-_ox,3]
_A=cv2.GaussianBlur(cv2.erode((_A>0.5).astype(np.float32),k3),(0,0),1.5)[...,None]
B02['l']=(_l*_A+cv2.GaussianBlur(_l,(0,0),5)*(1-_A)).astype(np.float32); B02['lo']=cv2.erode(B02['l'],k3); B02['hi']=cv2.dilate(B02['l'],k3)
# ---------- clouds
yv=np.arange(640,dtype=np.float32)
AMP=(0.30-0.12*np.clip((yv-250)/310,0,1))[:,None]
LR1=np.log(np.maximum(R1,1e-3))
CM=P2['CM'][:640]
def clouds(img,t):
    s=P1*(t%T)/T; xsrc=(np.arange(W)-s)%P1
    i0=np.floor(xsrc).astype(int); fr=(xsrc-i0).astype(np.float32); i1=(i0+1)%P1
    L=LR1[:,i0]*(1-fr)+LR1[:,i1]*fr
    f=np.exp(AMP*np.tanh(L))
    img[:640]*=(1+CM*(f-1))[...,None]
# ---------- windows (v01's 8 + 26 more), red far lights
WALL=V.WINS+P2['WX']
WM={w['idn']:(V.PR['wid']==w['idn']) for w in WALL}
def red_on(r,t):
    return 0.5+0.5*math.tanh(4*math.sin(TAU*(r['cyc']*(t%T)/T+r['ph'])))
# ---------- light pools follow the swinging bulbs
LITI=[i for i in range(len(BL)) if V.BP[i]['gain']>0]
BXs=np.array([BL[i]['x'] for i in LITI],float); x4=np.arange(W//4)*4.0+1.5
G4=np.exp(-((x4[None,:]-BXs[:,None])**2)/(2*260.0**2))
Lw4=P2['Lw4']; wf=V.PR['wf']
def bob_dx(i,t):
    ax,ay,px,py,c,s_=V.pose(i,t); b=BL[i]; lx,ly=b['x']-ax,b['y']-ay
    return (px+c*lx-s_*ly)-b['x']
def light_shift(img,t,bdx):
    g=np.array([V.BP[i]['gain'] for i in LITI]); d=np.array([bdx[i] for i in LITI])
    dxl=(G4*(g*d)[:,None]).sum(0)/np.maximum((G4*g[:,None]).sum(0),1e-6)*0.4/4.0
    h4,w4=Lw4.shape; mx=np.tile((np.arange(w4)-dxl).astype(np.float32),(h4,1)); my=np.tile(np.arange(h4,dtype=np.float32)[:,None],(1,w4))
    sh=cv2.remap(Lw4,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    r=np.clip(sh/np.maximum(Lw4,1e-4),0.9,1.1); r=cv2.resize(r,(W,H),interpolation=cv2.INTER_LINEAR)
    img*=(1+wf*(r-1))[...,None]
# ---------- tank glints
TK=P2['TANK']; tx0,ty0,tx1,ty1=TK['bb']; TN=[8,45,9]
def tanks(img,t,bdx):
    xs_=np.arange(tx0,tx1,dtype=np.float32)
    bx=np.array([BL[i]['x'] for i in TN],float)
    wgt=np.exp(-((xs_[None,:]-bx[:,None])**2)/(2*110.0**2)); wgt/=wgt.sum(0,keepdims=True)
    dx=(wgt*np.array([bdx[i] for i in TN])[:,None]).sum(0)*0.35
    gn=(wgt*np.array([V.bright(i,t) for i in TN])[:,None]).sum(0)
    h=ty1-ty0; mx=np.tile((np.arange(tx1-tx0)-dx).astype(np.float32),(h,1)); my=np.tile(np.arange(h,dtype=np.float32)[:,None],(1,tx1-tx0))
    sh=cv2.remap(TK['HL'],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    img[ty0:ty1,tx0:tx1]+=sh*gn[None,:,None]-TK['HL']
# ---------- plants
def plant(img,p,t):
    x0,y0,x1,y1=p['bb']; tf=int(t%T); cx,cy=p['pivc']
    th=math.radians(p['ang'][tf]); fa=math.radians(p['fa'])*(0.35+p['F'][tf])
    TH=p['w']*th+p['w']**2*fa*np.sin(TAU*p['fk']*tf/T+3*p['phi']+p['fph'])
    gy,gx=np.mgrid[y0:y1,x0:x1].astype(np.float32); dx=gx-cx; dy=gy-cy
    c=np.cos(TH); s=np.sin(TH)
    sx=(cx+c*dx+s*dy-x0).astype(np.float32); sy=(cy-s*dx+c*dy-y0).astype(np.float32)
    o=cv2.remap(p['rgba'],sx,sy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    lo=cv2.remap(p['lo'],sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    hi=cv2.remap(p['hi'],sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    np.clip(o,lo,hi,out=o)
    k=(1-P2['pole'][y0:y1,x0:x1])[...,None]; a=np.clip(o[...,3:4],0,1)*k
    d=img[y0:y1,x0:x1]; d*=(1-a); d+=o[...,:3]*k
def render(t):
    t=t%T
    img=P2['B'].copy()
    clouds(img,t)
    for w in WALL:
        v=V.win_off(w,t)
        if v>0: m=WM[w['idn']]; img[m]=img[m]*(1-v)+V.PR['off'][m]*v
    for r in P2['red']:
        x0,y0,x1,y1=r['bb']; v=1-red_on(r,t); d=img[y0:y1,x0:x1]; d[:]=d*(1-r['m']*v)+r['off']*r['m']*v
    for p in P2['plants']: plant(img,p,t)
    fm=V.floor_mod(t); img*=(1+V.PR['wf']*fm[None,:])[...,None]
    bdx={i:bob_dx(i,t) for i in set(LITI)|set(TN)}
    light_shift(img,t,bdx); tanks(img,t,bdx)
    xs=V.xs
    for k in ['S3','S2','S1']:
        L=V.PR['strings'][k]; pm=L['pm']; y0=L['y0']; h=pm.shape[0]
        dx,dy=disp(k,xs,t)
        mx=np.tile((xs-dx).astype(np.float32),(h,1)); my=np.ascontiguousarray(np.arange(h,dtype=np.float32)[:,None]-dy[None,:].astype(np.float32))
        wpm=cv2.remap(pm,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        lo=cv2.remap(L['lo'],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        hi=cv2.remap(L['hi'],mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        np.clip(wpm,lo,hi,out=wpm); img[y0:y0+h]+=wpm
    order=sorted(range(len(BL)),key=lambda i:BL[i]['y'])
    P_={i:V.pose(i,t) for i in order}; BR={i:(V.bright(i,t) if V.BP[i]['gain']>0 else 1.0) for i in order}
    for i in order:
        sp=V.PR['sprites'][i]; h,w=sp['sp'].shape[:2]
        Mx,X0,Y0,S=V.place(*P_[i],sp['x0'],sp['y0'],h,w)
        out=V.warp_clean(sp['sp'],sp['lo'],sp['hi'],Mx,S); out[...,:3]*=BR[i]; out[...,3]=np.clip(out[...,3],0,1)
        V.over(img,out,X0,Y0)
    for i in order:
        lg=V.PR['LGT'][i]; h,w=lg['l'].shape[:2]
        Mx,X0,Y0,S=V.place(*P_[i],lg['x0'],lg['y0'],h,w)
        V.add(img,V.warp_clean(lg['l'],lg['lo'],lg['hi'],Mx,S)*BR[i],X0,Y0)
    lv=b02_level(t)
    if lv>1e-4:
        h,w=B02['l'].shape[:2]; Mx,X0,Y0,S=V.place(*P_[2],B02['x0'],B02['y0'],h,w)
        q=lv/1.7; col=np.array([1.0,0.62+0.38*q,0.32+0.68*q],np.float32)
        V.add(img,V.warp_clean(B02['l'],B02['lo'],B02['hi'],Mx,S)*(lv*col),X0,Y0)
    return V.to8(V.tone(img))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='still':
        for t in [int(a) for a in sys.argv[2].split(',')]:
            cv2.imwrite('stage3/still_%04d.png'%t,cv2.cvtColor(render(t),cv2.COLOR_RGB2BGR))
    elif mode=='part':
        cv2.setNumThreads(1)
        a,b,fn=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','%dx%d'%(W,H),'-r','60','-i','-','-c:v','ffv1','-level','3','-g','1','-slices','16',fn],stdin=subprocess.PIPE)
        thumbs=[];mad=[];prev=render(a-1).astype(np.int16)
        for t in range(a,b):
            f=render(t); ff.stdin.write(f.tobytes())
            fi=f.astype(np.int16); mad.append(float(np.abs(fi-prev).mean())); prev=fi
            thumbs.append(cv2.resize(f,(440,160),interpolation=cv2.INTER_AREA))
        ff.stdin.close(); ff.wait()
        np.savez_compressed(fn+'.qc.npz',mad=np.array(mad),thumbs=np.array(thumbs),a=a,b=b)

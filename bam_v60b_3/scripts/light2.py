# v59b light: the sign face only breathes a little, the light it throws breathes a lot (and grows / shrinks).
# one phase per lamp, two amplitudes: AF = face (lamp itself), AS = everything it lights. Amplitudes are +-share of visible brightness.
KEEP=lambda n: n.startswith('sb') or (n[0]=='b' and n[1:].isdigit())            # marquee bulbs and the bulb string: exactly v59
def setup_light():
    global LTT,AF,AS,MF,MS,LB_,NM
    NM=names; LTT=[];AF=[];AS=[];mf=[];ms=[]
    sc2={4:2,5:3,6:3,7:4,8:5}
    for i,(n,m,sp,a,tr,h) in enumerate(LT):
        if KEEP(n): LTT.append(tr); AF.append(a); AS.append(a); mf.append(M[i]); ms.append(0*M[i]); continue
        c,ph=CYC.get(n,(None,None)); key=next((k for k in FACE if n.startswith(k)),'')
        if c is None: c=[7,6,5,7,6][i%5]
        p=tr[0][2] if ph is None else ph*TAU
        LTT.append([(.84,c,p),(.12,sc2[c],tr[1][2]),(.06,3,tr[2][2])]); AF.append(FACE.get(key,.05)); AS.append(SPILL.get(key,.10))
        s=np.clip(bl(cv2.dilate(SRC[i].astype(np.float32),np.ones((5,5),np.uint8)),2.2)*1.15,0,1); s=np.maximum(s,SRC[i])
        mf.append(M[i]*s); ms.append(M[i]*(1-s))
    AF=np.array(AF,np.float32);AS=np.array(AS,np.float32); mfs=np.stack(mf); mss=np.stack(ms)
    dull=np.zeros((H//2,W//2),np.float32)
    for p in DULL: dull=np.maximum(dull,bl(hs(Q(*p)),2))
    import glob
    LETM=0; allf=0
    for q_ in glob.glob('keep/masks_*/*_face.png'):
        r_=lambda p:cv2.imdecode(np.fromfile(p,np.uint8),0).astype(np.float32)/255
        n_=os.path.basename(q_)[:-9]
        if n_ in NEONS: LETM=np.maximum(LETM,r_(q_.replace('_face','_letters')))
        else: allf=np.maximum(allf,r_(q_))
    globals()['HKEEP']=T(1-.8*np.clip(cv2.GaussianBlur(np.maximum(LETM,allf).astype(np.float32),(0,0),2),0,1))    # halos and wall light stay off lettering and panels
    mss*=1-.45*dull; mss*=1-.75*np.clip(bl(hs(allf),2),0,1)*(1-dull); MF=T(mfs).reshape(len(LT),-1); MS=T(mss).reshape(len(LT),-1)
    LB_=T(np.maximum(bl(hs(Bl@np.array([.2126,.7152,.0722],np.float32)),16),.010))
def phase(t): return np.array([osc(t,tr) for tr in LTT],np.float32)             # -1..1
def light_d(t,face=True):
    x=phase(t); d=1+(AF if face else AS)*(x-.1)
    for i,(n,m,sp,a,tr,h) in enumerate(LT):
        if KEEP(n): d[i]=1+a*(x[i]-.22)
    if iF is not None:
        q=((t-380)%952)/60.
        if q<2.6: d[iF]-=(.10 if face else .16)*math.sin(math.pi*q/2.6)**2
    if sel_ is not None: d=np.where([n in sel_ for n in names],d,1.).astype(np.float32)
    return d.astype(np.float32)
sel_=None
def qx(t,ns):            # 0..1 strength of a group of lamps
    if sel_ is not None and not any(n in sel_ for n in ns): return .5
    x=phase(t); return float(np.clip(.5+.5*np.mean([x[names.index(n)] for n in ns])/ (1. if len(ns)<3 else .75),0,1))
HY,HX=torch.meshgrid(torch.arange(H//2,device=dev)*2+1.,torch.arange(W//2,device=dev)*2+1.,indexing='ij')
def setup_pools():
    global PO,PK
    PO=[]; bad=np.zeros((H//2,W//2),np.float32)
    for i,(n,*_) in enumerate(LT):
        if not KEEP(n) or n[0]=='b': bad=np.maximum(bad,SRC[i])
    bad=np.clip(bl(cv2.dilate(bad.astype(np.float32),np.ones((5,5),np.uint8)),2.5)*1.2,0,1)
    for p in DULL: bad=np.maximum(bad,.55*bl(hs(Q(*p)),2))
    if 'NOPOOL' in globals():
        for p in NOPOOL: bad=np.maximum(bad,bl(hs(Q(*p)),3))
    if 'day' in globals(): bad=np.maximum(bad,np.clip(bl(day.astype(np.float32),2)*1.3,0,1))      # no lamp reaches the sky or the towers
    PK=T(1-bad)
    for lamps,x,y,rx,ry,rot,col,am in POOLS:
        a=math.radians(rot); u=(HX-x)*math.cos(a)+(HY-y)*math.sin(a); v=-(HX-x)*math.sin(a)+(HY-y)*math.cos(a)
        PO.append((lamps.split('+'),(u/rx)**2+(v/ry)**2,T(COL[col])[:,None,None],am))
def light_field(t):
    """G (3,h,w) at half res: painted light x breathing, plus pools of extra light that open and close with their lamp"""
    df,ds=light_d(t),light_d(t,False)
    g=1+(T(df**2.2-1)[None]@MF+T(ds**2.2-1)[None]@MS).reshape(1,H//2,W//2)
    P=0
    for ls,r2,col,am in PO:
        q=qx(t,ls); s=.74+.52*q                                                  # radius
        P=P+col*(PGAIN*am*(.22+1.0*q)*torch.exp(-r2/(2*s*s)))
    return g,P*PK[None]
def setup_halo():
    global HL2
    HL2=[]
    for ns,ga,sc_ in HALO:
        ix=[names.index(n) for n in ns]; c_=hs(Il*np.max([LT[i][1] for i in ix],0)[...,None])
        HL2.append((ns,T(bl(c_,8*sc_)*ga*.5).permute(2,0,1),T(bl(c_,22*sc_)*ga*1.2).permute(2,0,1),T(bl(c_,46*sc_)*ga*1.9).permute(2,0,1)))
def halo2(img,t):
    o=u=0                      # u: the same halo held still, used on dark neon boards so the board itself does not pump
    for ns,a,b,c in HL2:
        q=.5 if len(ns)>9 else qx(t,ns); o=o+a*(.10+.16*q)+b*(.04+.30*q)+c*.42*q*q; u=u+a*.18+b*.19+c*.14
    if 'HSTILL' in globals(): o=o+(u-o)*HSTILL
    if 'HDAY' in globals(): o=o*HDAY
    img+=F.interpolate(o[None],size=(H,W),mode='bilinear',align_corners=False)[0]*HKEEP
def lit(img,t):
    g,P=light_field(t); up=lambda a:F.interpolate(a[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    G=up(g); ex=up((P/LB_[None]).clamp(0,6)); img=shade(img,G); lu=(img*T((.2126,.7152,.0722))[:,None,None]).sum(0,keepdim=True)
    img=img*.35+lu*.65 if False else img
    add=(.45*img+.55*lu)*ex; img=img+add*(1-img.clamp(0,1))**2; return img,G*(1+.35*(ex.mean(0,keepdim=True)/(1+ex.mean(0,keepdim=True))))

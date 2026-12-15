import cloud1 as C1_
FA=mkfans([(1580,664,19,21,24,0.),(987,508,8,34,20,1.)])
# night clouds: the round painted heaps already in the plate, redrawn in three depths and drifting one way. near 61 px, mid 50 px, far 31 px in 3 s
sx0,sx1,SY=516,1560,480; C1_.HT=SY; C1_.LIT,C1_.MID,C1_.SHD=[np.array(c,np.float32)/255 for c in ((150,186,178),(88,132,134),(46,86,98))]
DK=[(C1_.cloud(660,[(60,420,200,60,1),(230,400,150,46,2),(400,426,210,64,3),(560,396,160,50,4)],10,3.6),.50),
    (C1_.cloud(1060,[(130,250,210,64,21),(420,150,130,40,22),(640,300,240,72,23),(930,190,170,50,24)],30,3.6),.72),
    (C1_.cloud(1300,[(180,120,330,96,31),(560,70,190,54,32),(840,190,300,88,33),(1140,80,250,70,34)],40,4.,warp=4),.85)]
ST_=[]
for d_,o_ in DK: a_=d_[...,3:]; ST_.append((torch.cat([T(lin(np.clip(d_[...,:3]/np.maximum(a_,1e-3),0,1))*a_*o_),T(a_*o_)],-1)).permute(2,0,1))
F_=lin(FIT.clip(0,1)); Sm=T(SKY[:SY,sx0:sx1]); SF=T(F_[:SY,sx0:sx1]).permute(2,0,1); hz=T(np.clip((yy[:SY,sx0:sx1]-250)/230,0,1))
def sky(img,t):
    c=SF.clone()
    for i_,C in enumerate(ST_):
        w=C.shape[2]; o=t/N*w; i=math.floor(o); f=o-i; ix=(torch.arange(sx0,sx1,device=dev)-i)%w; s=C[:,:,ix]*(1-f)+C[:,:,(ix-1)%w]*f
        k=1-.55*hz; c=c*(1-s[3:]*k)+s[:3]*k                                  # thinner where the sky is bright near the roofs
    v=img[:,:SY,sx0:sx1]; v.mul_(1-Sm).add_(c*Sm)
VA,V2,CH,AW,TP,BU,AC,L1_,L2_=piece('val',26),piece('val2',20),piece('cheol',20),piece('awn',22),piece('tarp',14),piece('bush',18),piece('awc',12),piece('lb1',18),piece('lb2',18)
sm01=lambda x:x*x*(3-2*x)
va_v=((VA.Y-(660+(VA.X-201)*.0700))/(60-(VA.X-201)*.052)).clamp(0,1.15)**1.25*sm01(((822-VA.X)/70).clamp(0,1))
v2_v=((V2.Y-(703+(V2.X-846)*.385))/30).clamp(0,1.1)**1.2*sm01(((V2.X-834)/24).clamp(0,1))
aw_v=((AW.Y-300)/88).clamp(0,1.1)**1.2*sm01(((AW.X-1908)/90).clamp(0,1))
tp_v=((TP.Y-(751+(TP.X-1421)*.78))/60).clamp(0,1)*sm01(((TP.X-1418)/10).clamp(0,1)); BOXM=1-cv2.GaussianBlur(Q((1443,855),(1510,852),(1510,960),(1424,960),(1424,932),(1427,893),(1442,893)),(0,0),.5); TPM=T(BOXM[TP.y0:TP.y1,TP.x0:TP.x1])
bu_v=((952-BU.Y)/140).clamp(0,1.1)**1.2; BUM=T(1-cv2.GaussianBlur(Q((1547,722),(1730,722),(1730,960),(1547,960)),(0,0),.5))[BU.y0:BU.y1,BU.x0:BU.x1]
ac_v=((AC.Y-(738-(AC.X-1387)*.74))/22).clamp(0,1)
exec(open('scripts/vinyl.py',encoding='utf8').read())
def hang(img,t):
    for f_ in VN: f_.draw(img,t)
    q=TAU*8*t/N
    g=sw(t,500,.35,.2); a=(VA.X)*TAU/270-q; VA.put(img,va_v*(8*g+3*torch.sin(a+.9)),va_v*(5.5*torch.sin(a)+1.5*g),sh=1+.20*va_v*torch.cos(a+.3))
    g=sw(t,900,.35,.2); a=(V2.X)*TAU/150-q; V2.put(img,v2_v*(4*g),v2_v*(3.2*torch.sin(a)),sh=1+.14*v2_v*torch.cos(a+.3))
    g=sw(t,2250,.4,.5); a=(AW.X)*TAU/430-q; AW.put(img,aw_v*(4*g),aw_v*(9.5*torch.sin(a)+2.5*g),sh=1+.36*aw_v*torch.cos(a+.3))
    g=sw(t,1450,.3,-.3); a=(TP.Y)*TAU/110-q; TP.put(img,tp_v*(3*g-1.6+1.2*torch.sin(a)),tp_v*1.5*torch.sin(a+1),sh=1+.12*tp_v*torch.cos(a),mask=TPM)
    g=sw(t,1530,.3,.4); a=(BU.X+BU.Y)*TAU/60-q*2; BU.put(img,bu_v*(8*g+1.4*torch.sin(a)),bu_v*(.8*torch.cos(a)),mask=BUM)
    g=sw(t,1410,.3,0.); a=(AC.X)*TAU/60-q; AC.put(img,ac_v*1.5*g,ac_v*1.8*torch.sin(a))
    CH.swing(img,-math.radians(1.8)*sw(t,1066,.4,-.2),(1066,414)); L1_.swing(img,-math.radians(2.4)*sw(t,1197,.35,.5),(1197,599)); L2_.swing(img,-math.radians(2.8)*sw(t,1280,.3,1.1),(1280,663))
    fans(img,t)
EV[:]=[(['win1'],500,1250,.35),(['upwin'],1700,2500,.35),(['glass'],2650,3250,.45),(['shopL'],1100,1750,.50),(['boxF'],3300,3750,.4)]
signb=cv2.GaussianBlur(Q((1552,722),(1724,722),(1724,960),(1552,960)),(0,0),.8); signj=cv2.GaussianBlur(Q((1552,0),(1732,0),(1732,362),(1552,362)),(0,0),.8)
bxl=cv2.GaussianBlur(Q((1004,866),(1062,862),(1066,960),(985,960),(985,905),(1004,903)),(0,0),.8)
WD=lambda a,b:(lambda h:a+b*np.clip(h,0,1)); LN=lambda a,b:(lambda h:a*np.clip(h,0,1)+b*np.clip(h,0,1)**2)
BS=((.16,.30,.30),(.40,.36,.36),(.70,.40,.34))
ST=[Paint('tmp/P_p.npy',1640,742,112,2.1,2.1,400,300,False,WD(.95,.95),LN(40,110),(5.,10.,19.),1.35,BS,.50,tf(.15,1.),(1.,.72,.50),1.1,.25,occ=np.maximum(signb,signj),lit=(.55,1.)),
    Paint('tmp/R_p.npy',1034,874,112,1.3,1.5,290,1500,False,WD(.95,.9),LN(-10,-70),(3.6,7.,13.),1.35,BS,.42,tf(.1,.95),(1.,.78,.54),1.05,.25,occ=bxl,lit=(.6,1.))]
# loose print sheets: never over the middle panel, never in front of sign lettering (scripts/flycheck.py)
FLY=[Flight([(.02,-260,700),(.09,130,790),(.16,330,850),(.23,560,800),(.30,740,830),(.37,800,900),(.43,850,1230)],126,92,26,18,.9),
     Flight([(.55,-260,120),(.62,120,160),(.69,350,120),(.76,560,230),(.83,760,320),(.89,900,200),(.95,960,-260)],112,82,24,18,3.1),
     Flight([(.12,1830,-260),(.18,1810,60),(.25,1830,330),(.32,1840,560),(.39,1830,800),(.46,2010,885),(.53,2250,850),(.60,2480,660),(.67,2920,560)],126,92,24,18,4.8),
     Flight([(.62,2160,-260),(.68,2130,60),(.75,2040,290),(.82,1990,560),(.89,2000,800),(.96,2260,860),(1.03,2520,790),(1.11,2920,700)],112,82,24,18,2.1)]
for f_ in FLY:
    for t_ in range(f_.i0+3,int(f_.t1)-3,4):
        x_=f_.pos(t_)[0]; assert x_+f_.w*.6<1120 or x_-f_.w*.6>1520,(t_,x_)
exec(open('scripts/kit2.py',encoding='utf8').read()); exec(open('scripts/extra4.py',encoding='utf8').read()); exec(open('scripts/leaf4.py',encoding='utf8').read())
def frame(t,steam=True):
    img=base_t.clone(); sky(img,t); g=light_field(t)[0]; G0=F.interpolate(g[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    haze(img,t,G0); [q.draw(img,t) for q in LS]; extra(img,t); hang(img,t); wires(img,t); img,G=lit(img,t); halo2(img,t)
    moth2(img,t,(1216,512),(70,40),8,.4,12); moth2(img,t,(1866,225),(96,66),7,2.2,14); moth2(img,t,(2506,110),(92,64),6,4.,15)
    if steam:
        for s in ST: s.draw(img,t,G)
    for f in FLY: f.draw(img,t)
    return tol(img.clamp(0,1)).clamp(0,1)

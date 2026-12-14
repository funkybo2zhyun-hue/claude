FA=[]
# clouds: thin broken streaks, darker than the evening sky, pink below; the near layer travels 42 px in 3 s
def streaks(w,h,seed,sx,sy,sl): f=puff(w,h,seed,sx,sy); return f
sx0,sx1,SY=940,1320,430; C1=T(puff(560,SY,5,26,7)); C2=T(puff(980,SY,14,58,13)); F_=lin(FIT.clip(0,1)); Sm=T(SKY[:SY,sx0:sx1]); SF=T(F_[:SY,sx0:sx1]).permute(2,0,1); hy_=T(np.clip(yy[:SY,sx0:sx1]/330,0,1))
ss_=lambda a,b,x:((x-a)/(b-a)).clamp(0,1)**2*(3-2*((x-a)/(b-a)).clamp(0,1))
def sky(img,t):
    c=SF.clone()
    for C,a,e,dk in ((C1,.65,.30,.52),(C2,.92,.15,.34)):
        w=C.shape[2]; o=t/N*w; i=math.floor(o); f=o-i; ix=(torch.arange(sx0,sx1,device=dev)-i)%w; s=C[:,:,ix]*(1-f)+C[:,:,(ix-1)%w]*f; m=ss_(e-.18,e+.38,s[0])*a; r=ss_(-.9,1.2,s[1])
        sh=SF*T((dk,dk*.92,dk*1.06))[:,None,None]; lt=SF*(T((1.02,.94,.98))[:,None,None]+T((.22,.10,.04))[:,None,None]*hy_); c=c*(1-m)+m*(sh*(1-r)+lt*r)
    v=img[:,:SY,sx0:sx1]; v.mul_(1-Sm).add_(c*Sm)
CL,BD,KN,FR,HO,DA,IN,H2=piece('clump',24),piece('bund',30),piece('knot',20),piece('frg',12),piece('hop',20),piece('dab',20),piece('ins',18),piece('h24',18)
cv=((CL.Y-205)/150).clamp(0,1)**1.25
_bx,_by,_ex,_ey=2380.,258.,2790.,10.; _bl=math.hypot(_ex-_bx,_ey-_by); _ux,_uy=(_ex-_bx)/_bl,(_ey-_by)/_bl; bf=(((BD.X-_bx)*_ux+(BD.Y-_by)*_uy)/_bl).clamp(0,1); bq=(BD.X-_bx)*-_uy+(BD.Y-_by)*_ux; bw=torch.sin(math.pi*bf)
kv=((KN.Y-322)/72).clamp(0,1.1)**1.4; fv=((FR.Y-(676+.30*(FR.X-1030)))/24).clamp(0,1)**1.3
def hang(img,t):
    q=TAU*8*t/N; g=sw(t,2500,.4,.2); g2=sw(t,2500,.3,1.0,lag=18); k=(bq/40).clamp(-1,1); d=bw*(19*g*(1+.10*k)+1.5*g2*k); BD.put(img,-_uy*d*.5,d*.95)
    g=sw(t,1530,.4,-.2); CL.put(img,cv*(13*g),cv*-.06*13*abs(g)+cv*0)
    g=sw(t,150,.2,.3); w=torch.sin((KN.Y-320)/72*3.4-q); KN.put(img,kv*(11*g+3.5*w),kv*(1.6*w),sh=1+.12*kv*torch.cos((KN.Y-320)/72*3.4-q))
    g=sw(t,1050,.2,.1); w=torch.sin((FR.X-1030)*.12-q); FR.put(img,fv*(4*g+1.2*w),fv*(1.2*w))
    IN.swing(img,-math.radians(1.6)*sw(t,855,.35,.4),(855,460)); HO.swing(img,-math.radians(2.0)*sw(t,925,.4,-.1),(926,269)); DA.swing(img,-math.radians(1.35)*sw(t,684,.45,.2),(684,602)); H2.swing(img,-math.radians(3.)*sw(t,2042,.3,0.),(2042,584))
EV[:]=[(['bigwin2'],620,1400,.35),(['smallwin'],700,1560,.35),(['farwin'],360,760,.35),(['shop'],2450,2950,.62),(['tallA'],3050,3600,.45)]
bell=R60['clump']['a']
# kitchen vent over the corner, a floor drain by the right shutter, a kettle behind the left door
pipe=cv2.GaussianBlur(np.maximum(Q((1440,112),(1800,82),(1800,112),(1440,138)),0),(0,0),.8)
stk=cv2.GaussianBlur(Q((808,872),(890,872),(890,960),(808,960)),(0,0),.8)
WD=lambda a,b:(lambda h:a+b*np.clip(h,0,1)); LN=lambda a,b:(lambda h:a*np.clip(h,0,1)+b*np.clip(h,0,1)**2)
BS=((.16,.30,.30),(.40,.36,.36),(.70,.40,.34))      # wide steps: no contour lines, the plume melts into the night
ST=[Paint('tmp/P_p.npy',858,905,112,1.75,2.35,470,0,False,WD(.95,.95),LN(-20,-60),(4.4,9.,17.),1.35,BS,.50,tf(.15,1.),(1.,.54,.62),1.05,.22,occ=stk,lit=(.55,1.)),
    Paint('tmp/S_p.npy',1386,186,64,1.9,1.5,186,900,True,WD(1.,1.3),LN(60,0),(3.4,6.,10.),1.5,BS,.44,tf(.3,1.05),(1.,.60,.72),.90,.5,lit=(.5,1.)),
    Paint('tmp/R_p.npy',2150,965,112,2.3,2.2,430,1900,True,WD(.9,1.1),LN(40,60),(6.5,13.,24.),1.2,BS,.42,tf(.1,.95),(.86,.50,.78),1.25,.22,lit=(.75,1.))]
# loose print sheets, 1.7 x larger. They never cross the middle panel (x 1120-1520, over the singer) and never pass in front of sign lettering:
# only over walls, shutters, roofs and the gaps between signs (scripts/flycheck.py tests the drawn outline on every third frame)
FLY=[Flight([(.02,-260,640),(.09,120,600),(.16,290,690),(.23,440,700),(.295,580,880),(.36,800,860),(.42,950,820),(.48,1020,1230)],126,92,22,16,.4),
     Flight([(.52,-260,800),(.59,90,720),(.66,220,540),(.73,250,330),(.80,330,160),(.87,480,150),(.94,500,-260)],112,82,22,16,2.6),
     Flight([(.135,1650,-260),(.195,1640,90),(.265,1720,300),(.34,1800,520),(.415,1890,760),(.49,2110,840),(.565,2330,700),(.64,2500,520),(.72,2920,420)],126,92,24,18,4.2),
     Flight([(.72,2390,-260),(.78,2380,120),(.85,2350,380),(.92,2420,640),(.99,2560,780),(1.07,2920,700)],112,82,26,20,1.5)]
for f_ in FLY:
    for t_ in range(f_.i0+3,int(f_.t1)-3,4):
        x_=f_.pos(t_)[0]; assert x_+f_.w*.6<1120 or x_-f_.w*.6>1520,(t_,x_)
exec(open('scripts/tarp.py',encoding='utf8').read()); exec(open('scripts/flyer.py',encoding='utf8').read()); exec(open('scripts/extra3.py',encoding='utf8').read())
def frame(t,steam=True):
    img=base_t.clone(); sky(img,t); g=light_field(t)[0]; G0=F.interpolate(g[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    haze(img,t,G0); hang(img,t); wires(img,t); [q.draw(img,t) for q in TP+FY]; img,G=lit(img,t); halo2(img,t)
    moth2(img,t,(1456,470),(92,70),8,.4,13); moth2(img,t,(2190,300),(84,46),6,2.2,14); moth2(img,t,(735,330),(80,40),7,4.,13)
    if steam:
        for s in ST: s.draw(img,t,G)
    for f in FLY: f.draw(img,t)
    return tol(img.clamp(0,1)).clamp(0,1)

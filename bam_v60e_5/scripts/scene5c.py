# v60c: tarp on the dark wall at the far left; newspaper paths that never pass in front of lettering or the middle panel
TP=[Tarp([(-30,96),(60,160),(150,231),(226,291),(284,340)],[(-34,344),(60,358),(150,384),(272,424)],11,ties=6,wx=110,ph=.2,warm=.40,seams=(.46,),fold=66,rag=.7,lit=(.094,.070,.058),mid=(.014,.034,.041))]
FLY=[Flight([(.035,240,-280),(.10,262,120),(.17,232,430),(.235,250,720),(.30,420,815),(.36,610,790),(.41,672,640),(.46,640,790),(.515,700,1240)],152,109,30,18,.4),
     Flight([(.55,700,1240),(.62,690,830),(.68,650,650),(.74,560,790),(.80,360,800),(.86,220,640),(.92,262,330),(.965,258,70),(1.01,200,-280)],128,92,30,18,2.8),
     Flight([(.26,1960,1240),(.32,1975,905),(.37,1800,900),(.42,1690,720),(.47,1790,540),(.52,1935,330),(.57,2090,262),(.62,2310,345),(.67,2500,300),(.73,2960,170)],152,109,24,14,4.4),
     Flight([(.79,2440,1240),(.85,2450,850),(.90,2500,760),(.945,2590,800),(1.00,2960,690)],128,92,24,14,1.7)]
# the plate had a small patch with a colour step along y=300 on the left wall (x 236-290): repaint it from the wall above
def _tone():
    b=Bl.copy(); e=np.interp(xx,[232,262,284,300],[296,315,332,346]); src=np.roll(b,14,0); lo=lambda a:cv2.GaussianBlur(a,(0,0),5)
    for x0,x1 in ((236,292),):
        col=np.median(b[284:298,x0:x1],0); col=cv2.GaussianBlur(col[None],(0,0),3,borderType=cv2.BORDER_REPLICATE)[0]; c2=np.median(b[300:330,x1:x1+10],(0,1)); k=np.linspace(0,1,x1-x0)[:,None]**2
        fl=np.tile((col*(1-k)+c2*k)[None],(60,1,1)); g=b[240:300,x0:x1]/np.maximum(lo(b)[240:300,x0:x1],1e-4); p=fl*g[::-1]
        w=np.clip((e-4-yy)/3,0,1)*np.clip((yy-298)/2,0,1)*np.clip((x1-xx)/8,0,1)*np.clip((xx-x0)/2,0,1); w=w[298:358,x0:x1,None]; b[298:358,x0:x1]=b[298:358,x0:x1]*(1-w)+p*w
    return b.astype(np.float32)
Bl=_tone(); base_t=T(Bl).permute(2,0,1)

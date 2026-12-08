import cv2,numpy as np,sys,subprocess
from fx import *
import fx3
from fx2 import lights,lightfx,bokeh_setup,bokeh_apply,BEAT,lens_bokeh_setup,lens_bokeh_apply
OW,OH=1320,480; FPS=30; N=int(round(T*FPS))
P=cv2.imread('H1_v18.png').astype(np.float32)/255.; H,W=P.shape[:2]
yy,xx=np.mgrid[0:H,0:W]
# ---- fairy-light canopies (strings), each bulb own values
g=P.mean(2); th=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
dens=cv2.GaussianBlur((th>0.12).astype(np.float32),(0,0),14)
canopy=cv2.morphologyEx((dens>0.035).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); canopy[548:,:]=0
STATIC=np.zeros((H,W),np.uint8)
STATIC[322:395,480:685]=1; STATIC[345:560,198:335]=1; STATIC[283:332,100:825]=1
STATIC[235:540,832:892]=1; STATIC[140:620,905:950]=1; STATIC[300:615,85:128]=1
STATIC[0:255,465:875]=1; STATIC[155:310,1015:1145]=1; STATIC[0:110,1275:1640]=1
canopy[STATIC>0]=0
WARM=(cv2.GaussianBlur(P,(0,0),1.0)[...,2]-cv2.GaussianBlur(P,(0,0),1.0)[...,0]>0.10).astype(np.uint8)   # string lights are warm; sky gaps between branches are blue
GROUPS={'right_trees':((xx>=1150)&(yy<540),(4,14),(0.6,0.95),5),'street_trees':((xx>=940)&(xx<1150)&(yy<540),(6,18),(0.5,0.85),5),
 'left_tree':((xx<480)&(yy<320),(6,18),(0.5,0.85),5),'far_glass':((xx>=340)&(xx<700)&(yy>=320)&(yy<540),(10,26),(0.25,0.55),3),
 'mid_trees':((xx>=480)&(xx<940)&(yy<540)&~((xx>=340)&(xx<700)&(yy>=320)),(8,22),(0.3,0.65),3),'left_edge':((xx<340)&(yy>=320)&(yy<548),(8,22),(0.3,0.6),3)}
BS={k:bulbs(P,(r&(canopy>0)&(WARM>0)).astype(np.uint8),seed=20+i,cr=cr,dr=dr,halo_k=hk) for i,(k,(r,cr,dr,hk)) in enumerate(GROUPS.items())}
# ---- building lights: every lit window / floor strip / facade patch, each own mode (beat blink / slow fade / off for a few bars)
BR={'left_tower':((xx>=465)&(xx<875)&(yy<255)),'centre_tower':((xx>=1015)&(xx<1145)&(yy>=155)&(yy<310)),
    'right_tower':((xx>=1275)&(xx<1640)&(yy<115)),'left_building':((xx<75)&(yy>=50)&(yy<500)),
    'shops_right':((xx>=1690)&(yy>=230)&(yy<530)),'shop_behind':((xx>=690)&(xx<835)&(yy>=330)&(yy<500)),'far_right_bld':((xx>=1640)&(yy<230))}
LS={k:lights(P,r.astype(np.uint8),thr=0.40,amin=15,amax=900,seed=40+i) for i,(k,r) in enumerate(BR.items())}
BOARD=(497,334,668,377)
PANES=[[(349,332),(494,332),(494,556),(349,556)],[(509,392),(663,392),(663,556),(509,556)],[(681,332),(830,332),(830,556),(681,556)]]
CAR=[]
GLASS_SWEEP=False   # 재현 12/8 18:27: shelter glass light sweep removed
for car,(every,ph,col,dirn) in enumerate([(16,0.10,(0.80,0.90,1.0),1),(32,0.62,(0.55,0.75,1.0),-1)]):
    for i,pn in (enumerate(PANES) if GLASS_SWEEP else []):     # one passing car = one streak travelling across all three panes in turn
        x0,x1=pn[0][0]-40,pn[1][0]+40
        if dirn<0: x0,x1=x1,x0
        k=i if dirn>0 else 2-i
        CAR.append(('sweep',dict(poly=pn,x=(x0,x1),y0=332,w=9,halo=0.45,skew=0.30,op=0.55 if car==0 else 0.42,every=every,dur=1.3,ph=ph-k*1.15/(every*BEAT),col=col)))
CAR+=[('sweep',dict(poly=[(0,548),(1808,548),(1808,600),(0,600)],x=(-300,2100),y0=548,w=160,skew=0,op=0.22,every=16,dur=7.0,ph=0.02,col=(0.6,0.8,1.0))),
     ('sweep',dict(poly=[(0,548),(1808,548),(1808,600),(0,600)],x=(2100,-300),y0=548,w=130,skew=0,op=0.16,every=32,dur=8.0,ph=0.55,col=(0.45,0.6,1.0)))]
LCFG=[dict(kind='lamp',c=(62,72,24),cone=170,glow=0.45,pers=[16,32]),
      dict(kind='lamp',c=(1478,128,24),cone=0,glow=0.35,pers=[32]),
      dict(kind='lamp',c=(976,380,12),cone=60,glow=0.4,pers=[16]),
      dict(kind='lamp',c=(1044,370,12),cone=60,glow=0.4,pers=[16,32]),
      dict(kind='box',rect=(205,345,325,552),stutters=2,dep=(0.06,0.1),feather=1.5),
      dict(kind='box',rect=(838,280,882,522),thr=0.30,stutters=1,dep=(0.06,0.1)),
      dict(kind='pool',poly=[(150,608),(335,608),(350,646),(135,646)],feather=9,link=4,gain=0.9),          # lightbox spill on pavement, follows the box
      dict(kind='pool',poly=[(860,600),(890,600),(900,640),(845,640)],feather=6,link=5,gain=0.8),           # info-panel spill
      dict(kind='lamp',c=(497,297,5),thr=0.55,cone=0,glow=0.5,pers=[32]),                                  # shelter roof downlights
      dict(kind='lamp',c=(707,298,5),thr=0.55,cone=0,glow=0.5,pers=[32]),
      dict(kind='lamp',c=(760,295,5),thr=0.55,cone=0,glow=0.5,pers=[16]),
      dict(kind='lamp',c=(720,317,7),thr=0.55,cone=0,glow=0.45,pers=[16,32]),
      dict(kind='pool',poly=[(350,612),(725,612),(738,646),(345,646)],feather=12,link=8,gain=1.4),          # roof light pool under the shelter
      dict(kind='window',rect=(345,550,700,590),thr=0.3,orange=True,feather=1.2,dep=(0.10,0.14),pers=[32]),  # heated bench cushions slow warm glow
      dict(kind='pool',poly=[(740,600),(1808,600),(1808,645),(745,645)],feather=14,dep=(0.04,0.07),pers=[32]),
]+[dict(kind=k,**v) for k,v in CAR]
FX3=fx3.setup(P,LCFG,seed=5)
BOK=lens_bokeh_setup(OH,OW,n=30,seed=11)
import grade
for _b in BOK: _b['op']*=0.4     # bokeh calmer over the darker base
for _b in BOK: _b['lives']=[(x0,y0,vx*1.5,vy*1.5) for x0,y0,vx,vy in _b['lives']]   # 재현 12/8 19:40: bokeh drift 1.5x
PG,KEEP=grade.kill(P)      # 재현 12/8: kill the base, keep the lights
def frame(t):
    o=PG.copy()
    for B in BS.values(): o=twinkle(o,B,t)
    for L in LS.values(): o=lightfx(o,L,t)
    x0,y0,x1,y1=BOARD; v=0.18*(0.5-0.5*np.cos(2*np.pi*(t/BEAT)/8))
    o[y0:y1,x0:x1]*=1-v
    o=fx3.apply(o,FX3,t)
    o=cv2.resize(np.clip(o,0,1),(OW,OH),interpolation=cv2.INTER_AREA)
    return lens_bokeh_apply(o,BOK,t,int(round((t)*30)))
if __name__=='__main__':
    for k,B in BS.items(): print('bulbs',k,B['n'])
    for k,L in LS.items(): print('lights',k,len(L['E']),'modes',np.bincount([e[5] for e in L['E']],minlength=3))
    if sys.argv[1]=='still':
        cols={'left_tower':(255,255,255),'centre_tower':(255,200,0),'right_tower':(0,255,255),'left_building':(255,0,255),'shops_right':(0,255,0),'shop_behind':(0,128,255),'far_right_bld':(200,200,0)}
        ov=(P*255).astype(np.uint8)//3
        for k,B in BS.items(): ov[B['idx']>0]=(0,0,200)
        for k,L in LS.items():
            for x0,y0,x1,y1,mk,*_ in L['E']: ov[y0:y1,x0:x1][mk[...,0]>0.5]=cols[k]
        cv2.imwrite('h1i_map.png',ov)
        for t in [0,3,7]: cv2.imwrite(f'h1i_{t}.png',(frame(t)*255).astype(np.uint8))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{OW}x{OH}','-r',str(FPS),'-i','-','-c:v','ffv1','-pix_fmt','bgr0',sys.argv[2]],stdin=subprocess.PIPE)
        for i in range(N): p.stdin.write((frame(i/FPS)*255+0.5).astype(np.uint8).tobytes())
        p.stdin.close(); p.wait()

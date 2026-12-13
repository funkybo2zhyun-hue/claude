import sys; sys.path.insert(0,'scripts'); from geo import *
f=rd('repo/bam_v55/final_5.png'); g=np.clip(f*1.5+12,0,255).astype(np.uint8); S=3
g=cv2.resize(g,None,fx=S,fy=S,interpolation=2)
def pl(p,c,cl=False): cv2.polylines(g,[np.round((np.asarray(p)+.5)*S*16).astype(np.int32)],cl,c,1,cv2.LINE_AA,4)
for k,(p,h,a,c) in WIRES.items():
    q=wire_path(p)[0]; pl(q,(0,255,0)); t=np.gradient(q,axis=0); t/=np.hypot(*t.T)[:,None]; nn=np.c_[-t[:,1],t[:,0]]
    pl(q+nn*h,(255,255,0)); pl(q-nn*h,(255,255,0)); cv2.putText(g,k,tuple(int(v*S) for v in p[len(p)//2]),0,.6,(0,0,255),2)
for k,v in LAN.items(): pl(v[0],(0,255,0),True)
for p in (BIG_BODY,BIG_CAP,BIG_ROD,PAPER): pl(p,(0,255,0),True)
for x,y,r in BULBS+GLOBES: cv2.circle(g,(int(x*S),int(y*S)),r*S,(0,255,0),1)
for n,(x0,y0,x1,y1) in dict(o1=(1100,0,1580,330),o2=(970,330,1580,640),o3=(1570,600,1830,830),o4=(50,380,420,960),o5=(2110,60,2640,480),o6=(2110,710,2350,960)).items(): cv2.imwrite('tmp/%s.png'%n,g[y0*S:y1*S,x0*S:x1*S])

# painted cumulus decks: union of round lobes, three flat tones, dissolving base - same brush language as the clouds in the plate
import numpy as np, cv2
HT=380
def noise(h,w,seed,s):
    r=np.random.RandomState(seed); n=np.tile(r.randn(h,w).astype(np.float32),(1,3)); n=cv2.GaussianBlur(n,(0,0),s)[:,w:2*w]; return n/n.std()
LIT,MID,SHD=[np.array(c,np.float32)/255 for c in ((240,208,204),(188,148,170),(134,117,154))]
def cloud(P,items,seed,edge=3.2,sc=1.,top=1.,warp=3.):
    """items: (x centre, base y, width, height, seed). returns premultiplied RGB + alpha on a strip that wraps at P"""
    A=np.zeros((HT,P),np.float32); C=np.zeros((HT,P,3),np.float32)
    Y,X=np.mgrid[0:HT,0:P].astype(np.float32); X=X+noise(HT,P,seed,11)*warp*.8+noise(HT,P,seed+1,4.5)*warp*.16; Y=Y+noise(HT,P,seed+2,9)*warp*.6
    MO=noise(HT,P,seed+5,7)+.6*noise(HT,P,seed+6,3)
    for cx,by,w,h,sd in items:
        r=np.random.RandomState(sd); L=[]; n=max(3,int(round(w/h*1.7)))
        pk=r.uniform(-.25,.25)
        for i in range(n):      # back row: the tall heads
            u=((i+.5)/n*2-1)*.80+r.uniform(-.07,.07); e=np.clip(1-abs(u-pk)**1.5*.9,.12,1); R=h*(.17+.20*e)*r.uniform(.85,1.2); L.append((cx+u*w*.5,by-h*(.18+.50*e)*r.uniform(.85,1.12),R,0.))
        for i in range(n+1):    # front row: lower, smaller heads
            u=((i+.5)/(n+1)*2-1)*.92+r.uniform(-.08,.08); R=h*.23*r.uniform(.7,1.25)*(1-.35*abs(u)); L.append((cx+u*w*.5,by-h*.20*r.uniform(.8,1.5)*(1-.4*abs(u)),R,.24))
        dm=np.full((HT,P),1e3,np.float32); sh=np.zeros((HT,P),np.float32); ac=np.zeros((HT,P),np.float32)
        for x,y,R,fr in L:
            dx=(X-x+P/2)%P-P/2; dy=Y-y; d=np.hypot(dx,dy)-R; l=np.clip(-(dy*.90+dx*.35)/R*.5+.5,0,1)-fr
            on=np.clip(.5-d/(.16*R+1.5),0,1); on=on*on*(3-2*on); sh=sh*(1-on)+np.maximum(l,sh*.62)*on; dm=np.minimum(dm,d)
        # fill the body between heads
        bx=(X-cx+P/2)%P-P/2; d=np.hypot(bx/(w*.46),(Y-by+h*.10)/(h*.30))-1; dm=np.minimum(dm,d*h*.30)
        dm=-cv2.GaussianBlur(cv2.morphologyEx(np.clip(-dm,-30,30),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),(0,0),.8)
        a=np.clip(.5-dm/edge,0,1); fb=np.clip((by+h*.06-Y)/(h*.52),0,1); fb=fb*fb*(3-2*fb); a=a*fb
        sh=cv2.GaussianBlur(sh,(0,0),max(1.5,h*.035)); v=np.clip((by-Y)/h,0,1); t=sh*.70+v*.50+MO*.05
        s1=np.clip((t-.22)/.30,0,1); s2=np.clip((t-.58)/.30,0,1); s1=s1*s1*(3-2*s1); s2=s2*s2*(3-2*s2)
        col=SHD+(MID-SHD)*s1[...,None]; col=col+(LIT-col)*s2[...,None]*top
        C=C*(1-a[...,None])+col*a[...,None]; A=A+a-A*a
    g=lambda q:cv2.GaussianBlur(np.concatenate([q[:,-40:],q,q[:,:40]],1),(0,0),1.1*sc)[:,40:-40]
    return np.dstack([g(C),g(A)])
def decks():
    far=cloud(640,[(40,372,210,92,1),(200,370,180,74,2),(345,374,220,100,3),(520,371,200,80,4),(610,372,150,86,5)],10,3.2)     # bank on the horizon
    puff=cloud(640,[(70,262,70,22,11),(250,236,54,15,12),(395,250,84,24,13),(560,228,48,14,14)],20,2.6,top=.75,warp=2)
    mid=cloud(1000,[(190,208,170,84,21),(332,120,44,13,27),(480,186,120,52,22),(700,214,200,96,23),(890,190,110,46,24)],30,3.2)
    near=cloud(1500,[(160,92,330,108,31),(520,60,210,70,32),(830,104,380,124,33),(1190,66,240,78,34),(1385,40,130,44,35)],40,3.6,warp=4)
    return [(far,1.,.0),(puff,.7,.0),(mid,1.,.0),(near,.96,.0)]
if __name__=='__main__':
    z=np.load('tmp/sky.npz'); G=z['G'][:HT,None,::-1]
    for i,(d,o,_) in enumerate(decks()):
        v=np.repeat(G,d.shape[1],1)*(1-d[...,3:]*o)+d[...,:3]*o; cv2.imwrite(f'tmp/ck{i}.png',(v[...,::-1]*255).clip(0,255).astype(np.uint8))

import numpy as np, sys
from PIL import Image
import fx2
from fx2 import W,H,yy,xx,SX,SY,R,ANG,HALF
HOR=520.0
def grade_cloud(rgba,t):
    rgba=rgba.astype(np.float32)/255
    a=rgba[...,3]; c=rgba[...,:3]
    Lm=(c[...,0]*0.3+c[...,1]*0.55+c[...,2]*0.15)
    v=np.clip((Lm-0.30)/0.62,0,1)
    v=v*v*(3-2*v)
    stops=np.array([[0.48,0.62,0.96],[0.66,0.78,1.0],[0.84,0.90,1.0],[1.0,1.0,1.0]],np.float32)
    pos=v*3; i=np.clip(pos.astype(int),0,2); f=(pos-i)[...,None]
    col=stops[i]*(1-f)+stops[i+1]*f
    # haze toward horizon (far)
    far=np.clip(1-(yy-HOR)/400,0,1)[...,None]**1.3
    hz=np.array([0.58,0.80,1.0],np.float32)
    fh=far*0.65+0.12
    col=col*(1-fh)+hz*fh
    # beam light falling on cloud tops: rainbow tint inside the beam wedge, on highlights
    aa=ANG/HALF; ins=np.clip(1-np.abs(aa)*0.85,0,1); edge=np.clip(ins/0.5,0,1)**1.6
    u=np.clip((aa+1)/2,0,1); spec=fx2.spectrum(u)
    flow=0.75+0.25*np.sin(2*np.pi*(R/260-2*t))
    k=(edge*flow*np.clip(1.0-(yy-HOR)/700,0.25,1))[...,None]*(v[...,None]**2.2)*0.5
    col=col*(1-k)+spec*k+spec*k*0.3
    from PIL import ImageFilter
    a=np.asarray(Image.fromarray((a*255).astype(np.uint8),'L').filter(ImageFilter.GaussianBlur(1.6)),np.float32)/255
    a=np.clip(a*1.15,0,1)
    return col,a
def frame(t,cl):
    img=fx2.SKY.copy()
    col,I,core=fx2.beam(t)
    calm=np.clip(1-np.clip((yy-560)/400,0,1)*0.55,0,1)[...,None]
    ab=I[...,None]*calm*0.95
    img=img*(1-ab)+col*ab+col*ab*0.15+core[...,None]*0.5
    cc,ca=grade_cloud(cl,t)
    img=img*(1-ca[...,None])+cc*ca[...,None]
    # light pool where the beam lands on the cloud sea
    br=1+0.06*np.sin(2*np.pi*2*t)
    pool=np.exp(-((xx-SX)/260)**2-((yy-HOR-30)/70)**2)*0.28*br+np.exp(-((xx-SX)/700)**2-((yy-HOR-40)/170)**2)*0.10*br
    img=img+pool[...,None]*np.array([1.0,0.98,0.95])
    skym=np.clip(1-(yy-HOR+40)/220,0.15,1)[...,None]
    img=img+fx2.streaks(t)[...,None]*np.array([0.85,0.92,1.0])*skym
    img=img+fx2.glitter(t)[...,None]*np.array([0.9,0.95,1.0])*skym
    img=img+fx2.star(t)
    img=np.where(img>0.8,0.8+0.2*np.tanh((img-0.8)/0.2),img)
    return np.clip(img,0,1)
if __name__=='__main__':
    t=float(sys.argv[1]); cl=np.array(Image.open(sys.argv[2]).convert('RGBA').resize((W,H),Image.BICUBIC))
    Image.fromarray((frame(t,cl)*255).astype(np.uint8)).save(sys.argv[3])

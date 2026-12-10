import sys,os,numpy as np,cv2,json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from bulbs_list import B
os.makedirs('qc',exist_ok=True); os.makedirs('masks/cutouts',exist_ok=True)
p8=cv2.imread('plate_2640x960.png'); c8=cv2.imread('clean_bg_2640x960.png'); H,W=p8.shape[:2]
J=json.load(open('elements.json',encoding='utf8'))
lab=cv2.imread('masks/bulbs_id_u8.png',0)
P=p8.astype(np.float32)/255; Y=(P[...,2]*0.2126+P[...,1]*0.7152+P[...,0]*0.0722)
J['plate_stats']=dict(mean_luma=round(float(Y.mean()),4),pct_luma_above_0_8=round(float((Y>0.8).mean()*100),3))
C=c8.astype(np.float32)/255; Yc=(C[...,2]*0.2126+C[...,1]*0.7152+C[...,0]*0.0722)
J['clean_bg_stats']=dict(mean_luma=round(float(Yc.mean()),4),pct_luma_above_0_8=round(float((Yc>0.8).mean()*100),3))
J['static_objects']=['pole_left','pole_right','pole_1905','mast_733','mast_875','mast_1750','mast_2290','antenna1_rod','antenna2','antenna3','dish_1','dish_2']
J['files']=dict(plate='plate_2640x960.png',clean_bg='clean_bg_2640x960.png (bulbs, strings, drops, glow removed; sky refilled with original grain)',
  bulbs='masks/bulbs/Bxx.png + masks/bulbs_id_u8.png (value = index+1) + masks/cutouts/Bxx.png (RGBA)',
  strings='masks/strings/S1.png S2.png S3.png',halo_light='masks/_halo_light_f32.npy (plate - clean, additive light), masks/halos_soft.png',
  sky='masks/sky.png',far_towers='masks/far_towers.png',tower_windows='masks/tower_windows_id_u16.png',
  static='masks/static_all.png, masks/static_thin_objects.png',fg='masks/static_fg.png')
J['notes']=['bulb x,y = glass centre in plate px; attach = where its cord meets the string (pivot for swing)',
  'state: lit / lit_low (filament glow, little halo) / dim / dark (unlit glass) / empty_socket',
  'S2 is one swag made of two twisted conductors; S3 hangs under S2 from x~555 to the pole at x~1905',
  'warm light on the roof floor and masts is left in the background (light on surfaces), only sky glow was removed']
json.dump(J,open('elements.json','w',encoding='utf8'),ensure_ascii=False,indent=1)
COL={'lit':(80,255,80),'lit_low':(0,230,255),'dim':(0,150,255),'dark':(60,60,255),'empty_socket':(255,0,255)}
# cutouts
for i in range(len(B)):
    m=(lab==i+1).astype(np.float32)
    a=cv2.GaussianBlur(m,(0,0),0.6); a=np.maximum(a,m*0)
    ys,xs=np.nonzero(m)
    x0,x1,y0,y1=xs.min()-2,xs.max()+3,ys.min()-2,ys.max()+3
    rgba=np.dstack([p8[y0:y1,x0:x1],(np.clip(a[y0:y1,x0:x1],0,1)*255).astype(np.uint8)])
    cv2.imwrite('masks/cutouts/B%02d.png'%i,rgba)
def label(img,txt,org,col,sc=0.45):
    cv2.putText(img,txt,org,cv2.FONT_HERSHEY_SIMPLEX,sc,(0,0,0),3,cv2.LINE_AA); cv2.putText(img,txt,org,cv2.FONT_HERSHEY_SIMPLEX,sc,col,1,cv2.LINE_AA)
def title(img,t):
    cv2.rectangle(img,(0,0),(W,34),(0,0,0),-1); cv2.putText(img,t,(12,24),cv2.FONT_HERSHEY_SIMPLEX,0.75,(255,255,255),1,cv2.LINE_AA); return img
# 1 plate
p1=title(p8.copy(),'1  PLATE 2640x960 (Lanczos from 3616x1312)   mean luma %.3f   >0.8: %.2f%%'%(Y.mean(),(Y>0.8).mean()*100))
# 2 bulbs
v=cv2.convertScaleAbs(p8,alpha=1.25,beta=4)
for b in J['bulbs']:
    i=int(b['id'][1:]); m=(lab==i+1).astype(np.uint8); col=COL[b['state']]
    cn,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,cn,-1,col,1)
    ax,ay=b['attach']; cv2.circle(v,(ax,ay),2,(255,255,255),-1)
    x0,y0,x1,y1=b['bbox']; label(v,b['id'],(x1+2,min(y1,y0+12)),col,0.42)
p2=title(v,'2  BULBS 46 (contour + id, white dot = cord attach)   green lit 35 | yellow lit_low 4 | orange dim 1 | red dark 5 | magenta empty socket 1')
# 3 strings
v=(p8*0.55).astype(np.uint8)
SC={'S1':(255,90,255),'S2':(0,240,255),'S3':(255,190,0)}
for k,cc in SC.items():
    m=cv2.imread('masks/strings/%s.png'%k,0)>0; v[m]=cc
for s_ in J['strings']:
    k=s_['id']; m=cv2.imread('masks/strings/%s.png'%k,0)>0; ys,xs=np.nonzero(m)
    j=np.argmin(np.abs(xs-np.percentile(xs,35))); label(v,'%s (%d bulbs)'%(k,len(s_['bulbs'])),(int(xs[j])+6,int(ys[j])-10),SC[k],0.6)
bm=lab>0; v[bm]=(v[bm]*0.5+np.array((80,255,80))*0.5).astype(np.uint8)
p3=title(v,'3  STRINGS   S1 top cable (magenta)   S2 front swag, 2 twisted wires (yellow)   S3 far lower string (blue)   bulbs green')
# 4 sky / towers / windows / static
v=cv2.convertScaleAbs(p8,alpha=1.2,beta=4).astype(np.float32)
sky=cv2.imread('masks/sky.png',0)>0; tw=cv2.imread('masks/far_towers.png',0)>0; wm=cv2.imread('masks/tower_windows_id_u16.png',-1)>0
st=cv2.imread('masks/static_thin_objects.png',0)>0; fg=cv2.imread('masks/static_fg.png',0)>0
for m,cc,a in ((sky,(255,120,0),0.35),(fg,(0,90,160),0.25),(tw,(255,0,200),0.45),(st,(0,255,255),0.6),(wm,(255,255,255),0.9)):
    v[m]=v[m]*(1-a)+np.array(cc)*a
p4=title(v.astype(np.uint8),'4  SKY (blue)   FAR TOWERS (purple) + %d lit windows (white)   MASTS/ANTENNAS/DISHES/POLES (yellow, static)   ROOFTOP FG (brown, static)'%len(J['windows']))
# 5 clean
p5=title(c8.copy(),'5  CLEAN BACKGROUND   bulbs + strings + cords removed, sky glow removed   mean luma %.3f'%Yc.mean())
# 6 crops
picks=[(4,'B04 near lit, S1'),(15,'B15 dark teardrop, S2'),(28,'B28 big lit, S2')]
tiles=[]
chk=((np.indices((400,400)).sum(0)//8)%2*40+90).astype(np.uint8)
for i,txt in picks:
    b=J['bulbs'][i]; x0,y0,x1,y1=b['bbox']; cx=(x0+x1)//2; cy=(y0+y1)//2; hw=max(x1-x0,y1-y0)//2+14
    X0,X1,Y0,Y1=cx-hw,cx+hw,cy-hw,cy+hw
    a=p8[Y0:Y1,X0:X1]; cb=c8[Y0:Y1,X0:X1]
    m=(lab[Y0:Y1,X0:X1]==i+1).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),0.6)
    ck=np.dstack([chk[:a.shape[0],:a.shape[1]]]*3).astype(np.float32)
    cut=(a*m[...,None]+ck*(1-m[...,None])).astype(np.uint8)
    s=4
    big=[cv2.resize(t,None,fx=s,fy=s,interpolation=cv2.INTER_NEAREST) for t in (a,cut,cb)]
    row=np.hstack([np.vstack([a,np.zeros((big[0].shape[0]-a.shape[0],a.shape[1],3),np.uint8)]),np.zeros((big[0].shape[0],6,3),np.uint8)]+sum([[t,np.zeros((t.shape[0],6,3),np.uint8)] for t in big],[]))
    label(row,txt+'   100% | 400%: plate | cutout | clean bg',(6,16),(255,255,255),0.5)
    tiles.append(row)
hmax=max(t.shape[0] for t in tiles)
strip=np.hstack([np.vstack([t,np.zeros((hmax-t.shape[0],t.shape[1],3),np.uint8)]) for t in tiles])
if strip.shape[1]>W: strip=cv2.resize(strip,(W,int(strip.shape[0]*W/strip.shape[1])),interpolation=cv2.INTER_AREA)
p6=np.zeros((strip.shape[0]+40,W,3),np.uint8); p6[40:,:strip.shape[1]]=strip; title(p6,'6  100% CROPS + CUTOUTS')
for n,img in zip(['01_plate','02_bulbs_ids','03_strings','04_sky_towers_static','05_clean_bg','06_crops'],[p1,p2,p3,p4,p5,p6]):
    cv2.imwrite('qc/%s.jpg'%n,img,[cv2.IMWRITE_JPEG_QUALITY,92])
sheet=np.vstack([p1,p2,p3,p5,p6])
cv2.imwrite('qc/00_qc_sheet.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,88])
for f in sorted(os.listdir('qc')): print(f,os.path.getsize('qc/'+f)//1024,'KB')
print(np.unique([b['state'] for b in J['bulbs']],return_counts=True))

# sign face + lettering masks, one pair per sign (for a later no-lettering version with the same motion)
import sys,json; sys.path.insert(0,'scripts'); from geo import *
f=rd('repo/bam_v61/final_5.png').astype(np.float32); b=rd('repo/bam_v55/blank_5.png').astype(np.float32); print(b.shape)
en=dict(zip(['을지 노가리','노래방','잠깐','호프','골뱅이','밤무대','청춘호프','을지로|3가','우리둘이서','누구없소','먹태','경북 식당','오늘의|안주'],['nogari','noraebang','jamkkan','hopeu','golbaengi','bammudae','hof','euljiro3ga','uridulieseo','nuguEopso','meoktae','gyeongbuk','anju']))
lu=f@np.array([.114,.587,.299],np.float32); al=np.zeros((H,W),np.uint8); v=f.copy()*.45; J={}
for s in json.load(open('repo/bam_v55/signs_5.json',encoding='utf8'))['signs']:
    if s['main'] not in en: continue
    n=en[s['main']]; q=np.array(s['q'],np.float32); face=pm(q); area=face>.5
    med=cv2.medianBlur(f.clip(0,255).astype(np.uint8),5).astype(np.float32); dx=float(min(np.ptp(q[:,0]),np.ptp(q[:,1]))); k=int(dx*.30)|1; k=min(k,61)
    # lettering = what differs from the local face tone (opening/closing at stroke scale), both polarities
    y0,y1,x0,x1=max(0,int(q[:,1].min())-4),min(H,int(q[:,1].max())+4),max(0,int(q[:,0].min())-4),min(W,int(q[:,0].max())+4); g=lu[y0:y1,x0:x1].astype(np.uint8); K=cv2.getStructuringElement(2,(k,k))
    BX={'nogari':[('d',532,232,784,430)],'jamkkan':[('d',970,46,1092,310),('l',985,12,1080,42)],'bammudae':[('d',1586,54,1764,390),('l',1600,12,1750,47)],'golbaengi':[('d',907,722,953,850)],'hof':[('l',1850,45,2095,125)],'anju':[('d',2155,770,2304,938)],'nuguEopso':[('l',2320,440,2615,690)],'gyeongbuk':[('l',1838,625,2030,800)],'meoktae':[('l',2030,420,2140,530)],'noraebang':[('l',866,425,908,602)]}.get(n,[('l',x0,y0,x1,y1)])
    e=cv2.erode(area.astype(np.uint8),np.ones((2*int(dx*.04)+1,)*2,np.uint8)); m=np.zeros((H,W),np.float32)
    for pol,a0,b0,a1,b1 in BX:
        a0,a1,b0,b1=max(0,a0),min(W,a1),max(0,b0),min(H,b1); g=lu[b0:b1,a0:a1].astype(np.uint8); kk=min(k,(b1-b0)//2*2-1); K=cv2.getStructuringElement(2,(kk,kk)); g2=cv2.copyMakeBorder(g,kk,kk,kk,kk,cv2.BORDER_REPLICATE)
        d=((cv2.morphologyEx(g2,cv2.MORPH_CLOSE,K).astype(int)-g2) if pol=='d' else (g2.astype(int)-cv2.morphologyEx(g2,cv2.MORPH_OPEN,K)))[kk:-kk,kk:-kk]
        lo=8 if n=='anju' else 18; z=np.clip((d-lo)/(12 if n=='anju' else 30),0,1); m[b0:b1,a0:a1]=np.maximum(m[b0:b1,a0:a1],z)
    m*=e; m=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.7),0,1)*area
    cv2.imencode('.png',(face*255).astype(np.uint8))[1].tofile(f'keep/masks_5/{n}_face.png'); cv2.imencode('.png',(m*255).astype(np.uint8))[1].tofile(f'keep/masks_5/{n}_letters.png')
    v=v+face[...,None]*np.array([60,30,0]); v=v*(1-m[...,None])+m[...,None]*np.array([80,255,255]); J[n]=dict(text=s['main'],quad=s['q'],light={'nogari':['nogari'],'noraebang':['neon','neonframe'],'jamkkan':['jamkkan'],'hopeu':['hopeu'],'golbaengi':['golbaengi'],'bammudae':['bammudae'],'hof':['hof0','hof1','hof2','hof3'],'uridulieseo':['uri0','uri1','uri2','uri3','uri4']}.get(n,[]))
json.dump(J,open('keep/masks_5/signs.json','w',encoding='utf8'),ensure_ascii=False,indent=1); cv2.imwrite('tmp/masks.png',cv2.resize(v.clip(0,255).astype(np.uint8),(1980,720)))

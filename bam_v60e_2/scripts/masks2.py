# sign face + lettering masks, one pair per sign (for a later no-lettering version with the same motion)
import sys,json; sys.path.insert(0,'scripts'); from geo2 import *
f=rd('tmp/plate/final_2_v61.png').astype(np.float32); lu=f@np.array([.114,.587,.299],np.float32); v=f*.45; J={}
S={ # name: english, light names, boxes (polarity, x0,y0,x1,y1)
'에피소드':('episode',['ep0','ep1','ep2','ep3'],[('l',262,8,420,64)]),'청춘만화':('cheong',['cheong','chband'],[('d',636,100,716,284),('l',655,76,700,97)]),'과제곡':('gwa',['gwa','gwaband'],[('d',1676,98,1772,324),('l',1685,70,1752,92)]),
'인쇄':('inswae',['inswae'],[('d',1597,222,1634,300)]),'제본소':('jebon',['jebon'],[('d',620,578,662,690)]),'24시':('h24',['h24'],[('l',702,592,738,616)]),'반투명':('bantu',['bantu'],[('l',850,410,888,514)]),'철물':('cheol',['cheol'],[('d',936,412,976,486)]),'을지로|3가':('euljiro3ga',[],[('l',325,502,380,553)])}
for s in json.load(open('tmp/signs_2.json',encoding='utf8'))['signs']:
    if s['main'] not in S: continue
    n,ln,bx=S[s['main']]; q=np.array(s['q'],np.float32); face=pm(q); area=face>.5; dx=float(min(np.ptp(q[:,0]),np.ptp(q[:,1]))); k=min(int(dx*.30)|1,61); m=np.zeros((H,W),np.float32)
    for pol,a0,b0,a1,b1 in bx:
        g=lu[b0:b1,a0:a1].astype(np.uint8); kk=min(k,max(5,(b1-b0)//2*2-1)); K=cv2.getStructuringElement(2,(kk,kk)); g2=cv2.copyMakeBorder(g,kk,kk,kk,kk,cv2.BORDER_REPLICATE)
        d=((cv2.morphologyEx(g2,cv2.MORPH_CLOSE,K).astype(int)-g2) if pol=='d' else (g2.astype(int)-cv2.morphologyEx(g2,cv2.MORPH_OPEN,K)))[kk:-kk,kk:-kk]; lo=10 if n in('euljiro3ga',) else 18
        z=np.clip((d-lo)/(12. if lo==10 else 30.),0,1); m[b0:b1,a0:a1]=np.maximum(m[b0:b1,a0:a1],z)
    m=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.7),0,1)*area
    cv2.imencode('.png',(face*255).astype(np.uint8))[1].tofile(f'keep/masks_2/{n}_face.png'); cv2.imencode('.png',(m*255).astype(np.uint8))[1].tofile(f'keep/masks_2/{n}_letters.png')
    v=v+face[...,None]*np.array([60,30,0]); v=v*(1-m[...,None])+m[...,None]*np.array([80,255,255]); J[n]=dict(text=s['main'],quad=s['q'],light=ln)
json.dump(J,open('keep/masks_2/signs.json','w',encoding='utf8'),ensure_ascii=False,indent=1); cv2.imwrite('tmp/masks.png',cv2.resize(v.clip(0,255).astype(np.uint8),(1980,720)))

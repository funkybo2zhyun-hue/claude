# sign face + lettering masks, one pair per sign (for a later no-lettering version with the same motion)
import sys,json; sys.path.insert(0,'scripts'); from geo1 import *
f=rd('tmp/plate/final_1_v61.png').astype(np.float32); lu=f@np.array([.114,.587,.299],np.float32); v=f*.45; J={}
S={ # name: english, light names, boxes (polarity, x0,y0,x1,y1)
'8번연습실':('no8',['no8'],[('d',254,50,444,436),('l',262,6,430,48)]),'잠깐다방':('jamkkan',['jamcore','jamhalo'],[('l',510,20,622,305)]),'참고사항':('chamgo',[],[('d',782,126,878,436),('l',780,92,880,122)]),
'별자리서점':('star',['star'],[('d',934,44,1018,328),('l',930,8,1020,40)]),'동양철물':('dong',['dong'],[('d',774,516,888,616)]),'신호등 분식':('bunsik',['bunsik'],[('d',676,662,808,702)]),'노가리':('nogari',[],[('l',766,835,894,945)]),
'제본':('jebon',['jebon'],[('d',954,470,1024,530)]),'오래된노래':('oraedoen',[],[('d',1645,78,1735,350),('l',1640,48,1738,76)]),'개똥벌레':('bug',['bug'],[('l',1752,240,1845,285)]),'제주도 횟집':('jeju',['jeju'],[('l',1758,50,1908,180)]),
'인쇄':('inswae',[],[('d',1750,405,1778,475)]),'지업사':('jieopsa',[],[('d',1790,366,1844,482)]),'한일':('hanil',[],[('d',1856,345,1926,438)]),'대흥공구':('daeheung',[],[('l',1938,305,2068,436)]),
'휘파람':('whistle',['whistle'],[('d',2094,136,2238,414),('l',2110,106,2220,132)]),'실사출력':('print',['print'],[('d',1942,752,2064,950),('l',1960,727,2040,746)]),'명함':('card',['card'],[('d',1814,828,1910,950),('l',1840,810,1890,824)])}
for s in json.load(open('tmp/signs_1.json',encoding='utf8'))['signs']:
    if s['main'] not in S: continue
    n,ln,bx=S[s['main']]; q=np.array(s['q'],np.float32); face=pm(q); area=face>.5; dx=float(min(np.ptp(q[:,0]),np.ptp(q[:,1]))); k=min(int(dx*.30)|1,61); m=np.zeros((H,W),np.float32)
    for pol,a0,b0,a1,b1 in bx:
        g=lu[b0:b1,a0:a1].astype(np.uint8); kk=min(k,max(5,(b1-b0)//2*2-1)); K=cv2.getStructuringElement(2,(kk,kk)); g2=cv2.copyMakeBorder(g,kk,kk,kk,kk,cv2.BORDER_REPLICATE)
        d=((cv2.morphologyEx(g2,cv2.MORPH_CLOSE,K).astype(int)-g2) if pol=='d' else (g2.astype(int)-cv2.morphologyEx(g2,cv2.MORPH_OPEN,K)))[kk:-kk,kk:-kk]; lo=10 if n in('inswae','jieopsa','nogari') else 18
        z=np.clip((d-lo)/(12. if lo==10 else 30.),0,1); m[b0:b1,a0:a1]=np.maximum(m[b0:b1,a0:a1],z)
    m=np.clip(cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)),(0,0),.7),0,1)*area
    cv2.imencode('.png',(face*255).astype(np.uint8))[1].tofile(f'keep/masks_1/{n}_face.png'); cv2.imencode('.png',(m*255).astype(np.uint8))[1].tofile(f'keep/masks_1/{n}_letters.png')
    v=v+face[...,None]*np.array([60,30,0]); v=v*(1-m[...,None])+m[...,None]*np.array([80,255,255]); J[n]=dict(text=s['main'],quad=s['q'],light=ln)
json.dump(J,open('keep/masks_1/signs.json','w',encoding='utf8'),ensure_ascii=False,indent=1); cv2.imwrite('tmp/masks.png',cv2.resize(v.clip(0,255).astype(np.uint8),(1980,720)))

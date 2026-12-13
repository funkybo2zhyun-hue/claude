# what each element alone contributes to the 440x160 3 s change
import sys; sys.argv=['x','none']; exec(open('scripts/main1b.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
W8=T([.299,.587,.114])[:,None,None]; sm=lambda x:F.interpolate((x*W8*255).sum(0)[None,None],size=(160,440),mode='area')[0,0]
GR=[('큰 간판 (8번연습실·별자리서점·휘파람)',['no8','star','whistle','whband']),('중간 간판 (동양철물·분식·제본·제주도·실사출력·명함)',['dong','bunsik','jebon','jeju','print','card']),('네온 (잠깐다방·개똥벌레)',['jam','bug']),('가게 창문·문',['shop','door','upwin','sidewin']),('길 끝 불빛 30개',['far']),('벽·길 노을빛',['sun','road'])]
EXACT=[n for n in names]
def pick(keys): return [n for n in names if any((n==k if k[0] in 'bg' and k[1:].isdigit() else n.startswith(k)) for k in keys)]
_ld=light_d; sel=None
def light_d(t):
    d=_ld(t)
    if sel is not None: m=np.array([n in sel for n in names]); d=np.where(m,d,1.).astype(np.float32)
    return d
def run(fr,step=12):
    th=[sm(fr(t)) for t in range(0,N,step)]; n=len(th); k=180//step; D=torch.stack([(th[(i+k)%n]-th[i]).abs() for i in range(n)]); return D
def bare(t,**k):
    img=base_t.clone(); sky(img,t if k.get('sky') else 0); 
    if k.get('gl'): glass(img,t); rooms(img,t)
    G=1+(light_vec(t)[None]@Mt).reshape(1,H//2,W//2); G=F.interpolate(G[None],size=(H,W),mode='bilinear',align_corners=False)[0]
    if k.get('hz'): haze(img,t,G)
    wires(img,t if k.get('w') else 0); awning(img,t if k.get('w') else 0); img=shade(img,G); halo(img,t); return tol(img.clamp(0,1)).clamp(0,1)
R=[]
for nm,ks in GR: sel=pick(ks); R.append((nm,run(bare)))
sel=[]; R.append(('구름 3겹',run(lambda t:bare(t,sky=1)))); R.append(('고층 유리 반사·불 켜지는 방',run(lambda t:bare(t,gl=1)))); R.append(('전선 28가닥·차양',run(lambda t:bare(t,w=1)))); R.append(('길 끝 안개',run(lambda t:bare(t,hz=1)))); sel=None; R.append(('전체',run(frame)))
txt=[]; tiles=[]
from PIL import Image,ImageDraw,ImageFont
ft=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',17)
for nm,D in R:
    th=8; c=(D>th).float(); cov=c.mean((1,2)); pk=D.amax(0); reg=pk>th; inside=(D*reg).sum((1,2))/reg.sum().clamp(min=1)
    s='%-26s 화면 %.1f%% (최소 %.1f%%) | 닿는 넓이 %.1f%% | 그 안 평균 변화 %.0f/255, 최대 %.0f'%(nm,cov.mean()*100,cov.min()*100,reg.float().mean()*100,inside.mean(),pk.max()); txt.append(s); print(s)
    h=(D.mean(0)/30).clamp(0,1).cpu().numpy(); h=cv2.resize(h,(660,240),interpolation=cv2.INTER_CUBIC).clip(0,1); im=cv2.applyColorMap((h*255).astype(np.uint8),cv2.COLORMAP_INFERNO)[...,::-1]
    bg=cv2.resize((I*255).astype(np.uint8),(660,240),interpolation=3).mean(-1,keepdims=True)*.35; im=np.clip(im*(.25+.75*h[...,None])+bg*(1-h[...,None]),0,255).astype(np.uint8)
    p=Image.new('RGB',(660,270),(16,16,20)); p.paste(Image.fromarray(im),(0,30)); ImageDraw.Draw(p).text((8,4),'%s  ·  3초 변화 %.1f%%'%(nm.split(' (')[0] if nm!='알전구 줄 (흔들림)' else nm,cov.mean()*100),font=ft,fill=(255,255,255)); tiles.append(p)
Wc,Hc=3,(len(tiles)+2)//3; S=Image.new('RGB',(660*Wc+10*(Wc-1),270*Hc+10*(Hc-1)),(0,0,0))
for i,p in enumerate(tiles): S.paste(p,((i%Wc)*670,(i//Wc)*280))
S.save('out/map.png'); open('tmp/parts.txt','w',encoding='utf8').write('\n'.join(txt))
for q,(a,b) in {'왼쪽 면 0-1120':(0,187),'가운데 면 1120-1520':(187,253),'오른쪽 면 1520-2640':(253,440)}.items(): print(q,'%.1f%%'%((R[-1][1]>8).float()[:,:,a:b].mean()*100))

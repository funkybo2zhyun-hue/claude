import sys; sys.argv=['x','none']; exec(open('scripts/main.py',encoding='utf8').read().replace("if __name__=='__main__':","if False:"))
# sweep the loop without steam, keep per-region extreme frames
R=dict(wires=(1000,0,1580,620),lan=(1580,610,1830,830),big=(40,380,420,960),pap=(2110,700,2350,960))
ts=list(range(0,N,8)); fr={k:[] for k in R}
for t in ts:
    o=u8(frame(t,False))[...,::-1]
    for k,(x0,y0,x1,y1) in R.items(): fr[k].append(o[y0:y1,x0:x1].copy())
ref=(I[...,::-1]*255)
for k,(x0,y0,x1,y1) in R.items():
    a=np.stack(fr[k]).astype(np.int16); r=ref[y0:y1,x0:x1]
    g=a.mean(-1); e=[np.abs(v-np.median(g,0)).mean() for v in g]; i=int(np.argmax(e)); j=int(np.argmax([np.abs(v-g[i]).mean() for v in g])); print(k,ts[i],ts[j])
    s={'wires':1,'lan':3,'big':1,'pap':3}[k]
    
    if k=='wires':
        for n,(a0,b0,a1,b1) in dict(wa=(120,0,580,340),wb=(0,330,460,620),wc=(220,190,580,620)).items(): cv2.imwrite(f'tmp/e_{n}.png',np.hstack([cv2.resize(np.asarray(v).astype(np.uint8)[b0:b1,a0:a1],None,fx=2,fy=2,interpolation=2) for v in (a[i],a[j])]).clip(0,170)*1.5)
    cv2.imwrite(f'tmp/e_{k}.png',np.hstack([cv2.resize(np.asarray(v).astype(np.uint8),None,fx=s,fy=s,interpolation=2) for v in (r,a[i],a[j])]))

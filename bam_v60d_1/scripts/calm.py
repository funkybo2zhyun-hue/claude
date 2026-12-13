# v59b: places where the thrown light moved too much. factor = share of the light change that is kept there; very dark surfaces keep least.
def setup_calm():
    global MF,MS,PK,HKEEP,KMF
    k=np.ones((H,W),np.float32)
    for p,f in CALM: k=np.minimum(k,1-(1-f)*pm(poly(*p)))
    k=cv2.GaussianBlur(k,(0,0),14); km=T(hs(k)); let=0
    for n in NEONS:
        q=glob.glob('keep/masks_*/%s_letters.png'%n)[0]; let=np.maximum(let,cv2.imdecode(np.fromfile(q,np.uint8),0).astype(np.float32)/255)
    lm=T(np.clip(bl(hs(let),1.2)*1.4,0,1)); MF=MF*(km+(1-km)*lm).reshape(1,-1) if NEONS else MF
    MS=MS*km.reshape(1,-1); PK=PK*km; lf=T(np.clip(cv2.GaussianBlur(np.asarray(let,np.float32),(0,0),2)*1.4,0,1)); HKEEP=HKEEP*(T(k)*(1-lf)+lf)
import glob

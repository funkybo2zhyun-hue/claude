# ablate.py main34.py name... : which light layer moves a dark neon board
import sys; M_=sys.argv[1]; NS=sys.argv[2:]; sys.argv=['x','none']; exec(open('scripts/'+M_,encoding='utf8').read().replace("if __name__=='__main__':","if False:")); FLY=[]
KD=glob.glob('keep/masks_*')[0]; rdm=lambda p:T(cv2.imdecode(np.fromfile(p,np.uint8),0)/255.); W8=T((.299,.587,.114))[:,None,None]
def meas(tag):
    r={n:[] for n in NS}
    for t in range(0,N,48):
        y=(frame(t,False)*W8*255).sum(0)
        for n in NS: r[n].append(((y*BM[n]).sum()/BM[n].sum()).item())
    print(tag,' '.join('%s %.1f/%.1f%%'%(n,np.mean(v),np.ptp(v)/np.mean(v)*100) for n,v in r.items()))
BM={n:rdm(KD+f'/{n}_face.png')*(1-F.max_pool2d(rdm(KD+f'/{n}_letters.png')[None,None],13,1,6)[0,0]).clamp(0,1) for n in NS}
meas('all'); h_=halo2; halo2=lambda i,t:None; meas('no halo'); pk=PK; PK=PK*0; meas('no halo/pool'); MS=MS*0; meas('no spill'); m_=moth2; moth2=lambda *a:None; meas('no moth')

# render the rest pose (no motion, no pulse) and compare with the plate
exec(open('scripts/v1_render.py',encoding='utf8').read().replace("if __name__=='__main__':",'if False:'))
for k in STR: STR[k]['a1']=STR[k]['a1b']=STR[k]['a2']=STR[k]['br']=0
for p in BP: p['amp_own']=0; p['kdrive']=0; p['gain']=0
for w in WINS: w['start']=-10**6
floor_mod=lambda t: np.zeros(W)
r=cv2.cvtColor(render(0),cv2.COLOR_RGB2BGR); cv2.imwrite('stage2/rest.png',r)
o=cv2.imread('plate_2640x960.png').astype(int); r=r.astype(int)
d=np.abs(o-r).max(-1); print('rest vs plate mean abs %.3f p99 %d p99.9 %d max %d n>20 %d'%(np.abs(o-r).mean(),np.percentile(d,99),np.percentile(d,99.9),d.max(),(d>20).sum()))

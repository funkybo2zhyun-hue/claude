s=open('scripts/sky2.py',encoding='utf8').read()
s=s.replace("FP=520","FP=380").replace("for q in (N_,M_,F_):\n","N_=np.concatenate([N_,np.zeros((HT,200,4),N_.dtype)],1); M_=M_[:,:620].copy(); M_[:,-60:,3]*=np.linspace(1,0,60)[None]      # v60: three clearly different speeds, 900 / 620 / 380 px a loop\nfor q in (N_,M_,F_):\n")
open('scripts/sky60.py','w',encoding='utf8').write(s)

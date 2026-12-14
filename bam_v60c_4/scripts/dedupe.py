# same big working files in the new folder and the folder it came from: keep one copy on disk (hard link), compare every byte first
import os,hashlib,sys
h=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest(); s=0
for new,old in (('loop_v60c','loop_v60b'),('loop_v60c_3','loop_v60b_3'),('loop_v60d_1','loop_v60c_1'),('loop_v60c_4','loop_v60b_4')):
    for f in os.listdir(new+'/tmp'):
        a,b=new+'/tmp/'+f,old+'/tmp/'+f
        if os.path.isfile(b) and os.path.getsize(a)>2e7 and os.path.getsize(a)==os.path.getsize(b) and not os.path.samefile(a,b) and h(a)==h(b): os.link(b,a+'.lnk'); os.replace(a+'.lnk',a); s+=os.path.getsize(a); print(a)
print('%.1f GB'%(s/1e9))

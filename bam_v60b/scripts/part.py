import sys,glob,os,numpy as np,openvdb
n,dims,a,b=sys.argv[sys.argv.index('--')+1:]; nx,ny,nz=map(int,dims.split(','))
fs=sorted(glob.glob(f'tmp/{n}/cache/data/*.vdb'))[int(a):int(b)]; os.makedirs(f'tmp/{n}t',exist_ok=True)
m=np.zeros((len(fs),nz,ny,nx),np.uint8)
for i,p in enumerate(fs):
    g=openvdb.read(p,'density'); v=np.zeros((nx,ny,nz),np.float32); g.copyToArray(v,ijk=(0,0,0)); m[i]=np.clip(v.transpose(2,1,0)*255,0,255)
np.save(f'tmp/{n}t/rho.npy',m); print('PART',n,m.shape,m.max())

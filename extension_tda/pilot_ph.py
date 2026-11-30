import scipy.io as sio, numpy as np, sys, time
from ripser import ripser
rng=np.random.default_rng(2)
f,a,b,B,d_pca,nnull=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
d=sio.loadmat(f, squeeze_me=True)
ok=np.array([str(x)=='correct' for x in d['stopCondition']]); s=d['spks'][ok]; y=d['cueAngIdx'][ok].astype(int); tc=d['tc']
ss=s[:,(tc>=a)&(tc<b),:].astype(np.float32); nb=ss.shape[1]//B
R=np.sqrt(ss[:,:nb*B].reshape(len(y),nb,B,-1).sum(2))      # trials x bins x units
def cloud(R):
    X=R.reshape(-1,R.shape[2]); X=X-X.mean(0)
    keep=X.std(0)>0; X=X[:,keep]
    U,S,Vt=np.linalg.svd(X,full_matrices=False); Z=X@Vt[:d_pca].T
    return Z
def topbars(Z,maxdim=1):
    dg=ripser(Z,maxdim=maxdim,n_perm=min(600,len(Z)))['dgms']
    h1=dg[1]; l=np.sort(h1[:,1]-h1[:,0])[::-1] if len(h1) else np.array([0.])
    return l[:3], dg
t=time.time()
Z=cloud(R); l,dg=topbars(Z)
scale=np.median(np.linalg.norm(Z-Z.mean(0),axis=1))
nullmax=[]
for i in range(nnull):
    Rn=R.copy()
    for u in range(R.shape[2]): Rn[:,:,u]=R[rng.permutation(len(y)),:,u]   # per-neuron trial shuffle
    nullmax.append(topbars(cloud(Rn))[0][0])
nullmax=np.array(nullmax)
p=(1+np.sum(nullmax>=l[0]))/(1+nnull)
print(f'{f.split("/")[-1][:6]} win {a}-{b} B={B} pts={len(Z)} d={d_pca} | H1 top3 / median radius: {np.round(l/scale,3)} | null max mean {nullmax.mean()/scale:.3f} 95% {np.quantile(nullmax,0.95)/scale:.3f} | p={p:.3f} | {time.time()-t:.0f}s')

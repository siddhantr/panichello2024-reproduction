import scipy.io as sio, numpy as np, sys
from ripser import ripser
rng=np.random.default_rng(3)
f,a,b,B,k,nnull=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
d=sio.loadmat(f, squeeze_me=True)
ok=np.array([str(x)=='correct' for x in d['stopCondition']]); s=d['spks'][ok]; y=d['cueAngIdx'][ok].astype(int); tc=d['tc']
ss=s[:,(tc>=a)&(tc<b),:].astype(np.float32); nb=ss.shape[1]//B
R=np.sqrt(ss[:,:nb*B].reshape(len(y),nb,B,-1).sum(2))
idx=rng.permutation(len(y)); A,Bt=idx[:len(y)//2],idx[len(y)//2:]
def proj(R,A,Bt,y):
    XA=R[A].reshape(-1,R.shape[2]); yA=np.repeat(y[A],nb)
    M=np.stack([XA[yA==c].mean(0) for c in range(1,9)]); mu=M.mean(0)
    P=np.linalg.svd(M-mu,full_matrices=False)[2][:k].T
    XB=R[Bt].reshape(-1,R.shape[2]); return (XB-mu)@P, np.repeat(y[Bt],nb)
def bars(Z):
    h=ripser(Z,maxdim=1)['dgms'][1]; return np.sort(h[:,1]-h[:,0])[::-1][:3] if len(h) else np.zeros(1)
Z,yB=proj(R,A,Bt,y); sc=np.median(np.linalg.norm(Z-Z.mean(0),axis=1)); l=bars(Z)/sc
# null: shuffle cue labels in half A (subspace from random grouping) -> tests whether loop is cue-driven
nl=[]
for i in range(nnull):
    yp=y.copy(); yp[A]=rng.permutation(y[A]); Zn,_=proj(R,A,Bt,yp); nl.append(bars(Zn)[0]/np.median(np.linalg.norm(Zn-Zn.mean(0),axis=1)))
nl=np.array(nl)
# cyclic order of held-out cue means in top-2 of projected space
C=np.stack([Z[yB==c].mean(0) for c in range(1,9)]); c0=C.mean(0); P2=np.linalg.svd(C-c0)[2][:2].T; C2=(C-c0)@P2
ang=np.arctan2(C2[:,1],C2[:,0]); st=np.angle(np.exp(1j*np.diff(np.r_[ang,ang[0]])))
print(f'{f.split("/")[-1][:6]} {a}-{b} B={B} k={k} n={len(Z)} | H1 top3 {np.round(l,3)} ratio1/2 {l[0]/l[1]:.2f} | label-shuffle null 95% {np.quantile(nl,.95):.3f} p={(1+np.sum(nl>=l[0]))/(1+nnull):.3f} | held-out means cyclic={np.all(st>0) or np.all(st<0)} steps(deg)={np.round(np.degrees(st)).astype(int)}')

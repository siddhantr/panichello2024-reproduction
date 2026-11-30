import scipy.io as sio, numpy as np, glob, os, sys
rng=np.random.default_rng(1)
D=sys.argv[1]
def pm(X,y,reps=10):
    o=[]
    for r in range(reps):
        idx=rng.permutation(len(y)); tr,te=idx[:len(y)//2],idx[len(y)//2:]
        M=np.stack([X[tr][y[tr]==k].mean(0) for k in range(1,9)]); mu=M.mean(0)
        P=np.linalg.svd(M-mu,full_matrices=False)[2][:2].T
        Z=(X[te]-mu)@P; yt=y[te]; C=np.stack([Z[yt==k].mean(0) for k in range(1,9)]); c0=C.mean(0)
        R=np.linalg.norm(C-c0,axis=1).mean(); sig=np.concatenate([Z[yt==k]-C[k-1] for k in range(1,9)]).std(0).mean()
        ang=np.arctan2((C-c0)[:,1],(C-c0)[:,0]); st=np.angle(np.exp(1j*np.diff(np.r_[ang,ang[0]])))
        o.append((sig/R, float(np.all(st>0) or np.all(st<0))))
    return np.array(o).mean(0)
W={'early100-400':(100,400),'mid400-900':(400,900),'late900-1450':(900,1450)}
print('session  '+'  '.join(f'{k}[B100 s/R,cyc | B200 s/R,cyc]' for k in W))
for f in sorted(glob.glob(os.path.join(D,'*.mat'))):
    d=sio.loadmat(f, squeeze_me=True)
    ok=np.array([str(x)=='correct' for x in d['stopCondition']]); s=d['spks'][ok]; y=d['cueAngIdx'][ok].astype(int); tc=d['tc']
    row=[os.path.basename(f)[:6]]
    for k,(a,b) in W.items():
        ss=s[:,(tc>=a)&(tc<b),:].astype(np.float32)
        for B in (100,200):
            nb=ss.shape[1]//B
            X=np.sqrt(ss[:,:nb*B].reshape(len(y),nb,B,-1).sum(2)).reshape(-1,ss.shape[2]); yy=np.repeat(y,nb)
            r,c=pm(X,yy); row.append(f'{r:.2f},{c:.1f}')
    print(*row)

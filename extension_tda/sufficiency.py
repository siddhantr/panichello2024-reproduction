import scipy.io as sio, numpy as np, glob, os, sys
rng=np.random.default_rng(0)
D=sys.argv[1]; T0,T1=300,1450
def plane_metrics(X,y,reps=20):
    # X: points x units, y: cue idx 1..8. cross-validated cue plane
    out=[]
    for r in range(reps):
        idx=rng.permutation(len(y)); tr=idx[:len(y)//2]; te=idx[len(y)//2:]
        M=np.stack([X[tr][y[tr]==k].mean(0) for k in range(1,9)])
        mu=M.mean(0); U,S,Vt=np.linalg.svd(M-mu,full_matrices=False); P=Vt[:2].T
        Z=(X[te]-mu)@P; yt=y[te]
        C=np.stack([Z[yt==k].mean(0) for k in range(1,9)])
        c0=C.mean(0); R=np.linalg.norm(C-c0,axis=1).mean()
        res=np.concatenate([Z[yt==k]-C[k-1] for k in range(1,9)])
        sig=res.std(0).mean()
        ang=np.unwrap(np.arctan2(*(C-c0).T[::-1]))
        # cyclic order: angular steps between consecutive cues should have same sign, ~45deg
        steps=np.diff(np.r_[ang,ang[0]+np.sign(ang[-1]-ang[0])*2*np.pi]) if False else np.angle(np.exp(1j*np.diff(np.r_[ang,ang[0]])))
        mono=np.all(steps>0) or np.all(steps<0)
        out.append((R,sig,sig/R,mono))
    a=np.array(out,dtype=float); return a.mean(0)
print('session units trials(corr) min_trials/cue | B=50: s/R | B=100: s/R | B=200: s/R  cyclic_frac(B=200)')
for f in sorted(glob.glob(os.path.join(D,'*.mat'))):
    d=sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    ok=np.array([str(x)=='correct' for x in d['stopCondition']])
    s=d['spks'][ok]; y=d['cueAngIdx'][ok].astype(int); tc=d['tc']
    w=(tc>=T0)&(tc<T1); s=s[:,w,:].astype(np.float32)
    cnt=np.bincount(y,minlength=9)[1:]
    row=[os.path.basename(f).split(' ')[0].replace('.mat',''), s.shape[2], len(y), cnt.min()]
    for B in (50,100,200):
        nb=s.shape[1]//B
        r=np.sqrt(s[:,:nb*B].reshape(len(y),nb,B,-1).sum(2))   # trials x bins x units
        X=r.reshape(-1,r.shape[2]); yy=np.repeat(y,nb)
        R,sig,ratio,mono=plane_metrics(X,yy,reps=6)
        row+= ['%.2f'%ratio]
    row+=['%.2f'%mono]
    print(*row)

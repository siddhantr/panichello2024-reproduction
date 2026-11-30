import scipy.io as sio, numpy as np, glob, os, collections, sys
D=sys.argv[1]
for f in sorted(glob.glob(os.path.join(D,'*.mat'))):
    d=sio.loadmat(f, squeeze_me=True, struct_as_record=False)
    keys=[k for k in d if not k.startswith('__')]
    s=d['spks']; tc=d['tc']; ca=d['cueAng']
    sc=collections.Counter([str(x) for x in d['stopCondition']]) if 'stopCondition' in d else {}
    extra=[k for k in keys if k not in ('cueAng','cueAngIdx','isCorr','spks','stopCondition','tc')]
    print(os.path.basename(f), s.shape, 'tc[%g..%g] dt=%g'%(tc[0],tc[-1],tc[1]-tc[0]),
          'angs',np.unique(np.round(ca,1)), 'corr%.2f'%d['isCorr'].mean(), dict(sc), 'extra',extra)

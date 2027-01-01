import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import glob; from an1 import *
rng=np.random.default_rng(0)
for m in sys.argv[1].split(','):
    fs=[f for f in sorted(glob.glob(ROOT+f'/fact/{m}_*_*.npz')) if '.tmp' not in f]; print(m,len(fs))
    for c in ('11','01','10','00'):
        nf=0; per=collections.defaultdict(list)
        for f in fs:
            k=int(f[:-4].split('_')[-1]); z=np.load(f); te=z['te']; RM=np.zeros((d.N,d.T),np.float32); cal=z['cal'+c]; RM[cal]=z['rc'+c]
            t=tau_code(d,RM,peak(d,RM),cal,.05)
            if t is None: t=float(np.nextafter(np.float32(peak(d,RM)[cal[d.y[cal]==0]].max()),np.float32(9))); nf+=1
            RM[te]=z['te'+c]; j=first(d,RM,te,t); y=d.y[te]==1
            per[k].append(((j[~y]>=0).mean(),(j[y]>=0).mean(),dm(d,te[y],j[y]).mean()))
        sdE=np.std([np.mean([per[k][q][2] for k in per]) for q in range(min(len(v) for v in per.values()))]); A=np.array([np.mean(per[k],0) for k in sorted(per)]); print(' family',('unseen','seen')[int(c[0])],' benign',('unseen','seen')[int(c[1])],'FP %.3f det %.2f E %.1f'%tuple(A.mean(0)),' by fold FP',A[:,0].round(2),'E',A[:,2].round(1),'fallback',nf,'sd %.1f'%sdE,'E ex-WannaCry %.1f'%A[:5,2].mean(),flush=True)

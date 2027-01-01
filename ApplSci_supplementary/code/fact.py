"""Matched 2x2: family seen/unseen x benign program seen/unseen. Same test runs, same n_train, same calibration set in all four cells."""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,os; os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,CODE); from h import *
from joblib import Parallel,delayed
def cell(model,s,k):
    out=ROOT+f'/fact/{model}_{s}_{k}.npz'
    if os.path.exists(out): return
    d=load(); rng=np.random.default_rng(7000+10*s+k); OI=d.where('^orig'); by=lambda a: rng.permutation([i for i in OI if d.app[i]==a])
    f=by(RAN[k]); b=by(BEN[k]); te=np.r_[f[:5],b[:5]]; fs,bs=f[5:],b[5:]
    ot=[(by(RAN[j]),by(BEN[j])) for j in range(6) if j!=k]
    base=np.concatenate([np.r_[r[1:],q[1:]] for r,q in ot])          # 45+45 runs, always in training and in calibration
    xr=np.array([r[0] for r,q in ot]); xb=np.array([q[0] for r,q in ot]) # 5+5 filler runs for the "unseen" cells
    o={}
    for cf in (0,1):
        for cb in (0,1):
            slot=np.r_[fs if cf else xr, bs if cb else xb]; c=f'{cf}{cb}'
            r=rmx(conf(MODELS[model](d,np.sort(np.r_[base,slot]),s,list(range(24)))),d.L); o['te'+c]=r[te]
            cal=[];rc=[]
            for j in range(6):
                if j==k: continue
                x=lambda i: d.app[i] in (RAN[j],BEN[j])
                tr=np.array([i for i in np.r_[base,slot] if not x(i)]); ho=np.array([i for i in base if x(i)])
                q=rmx(conf(MODELS[model](d,np.sort(tr),s,list(range(24)))),d.L); cal.append(ho); rc.append(q[ho])
            o['cal'+c]=np.concatenate(cal); o['rc'+c]=np.concatenate(rc)
    np.savez_compressed(out,te=te,**o)
if __name__=='__main__':
    os.makedirs(ROOT+'/fact',exist_ok=True)
    Parallel(4)(delayed(cell)(m,s,k) for m in sys.argv[2:] for s in range(int(sys.argv[1])) for k in range(6))

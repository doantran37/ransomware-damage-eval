"""Logit transformation of the scores (Section 3.5). logit_e(p) = ln(p + e) - ln(1 - p + e): finite at p = 0 and p = 1, no clipping.
The threshold is selected again on the transformed scores with the rule of Section 3.5. -> chk8.json"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import os; os.environ.setdefault('OMP_NUM_THREADS','1'); from st import *; import json
from joblib import Parallel,delayed
EPS=(1e-7,1e-12,1e-15)
def lg(x,e): x=x.astype(np.float64); return np.log(x+e)-np.log((1.0-x)+e)
def cell(m,s):
    o=[]
    for te,RM,cal,RC in folds('fam',m,s):
        pk=peak(d,RC); t=tau_code(d,RC,pk,cal,.05)
        if t is None: t=float(np.nextafter(np.float32(pk[cal[d.y[cal]==0]].max()),np.float32(9)))
        j0=first(d,RM,te,t); y=d.y[te]==1; r=dict(E=dm(d,te[y],j0[y]).sum(),fp=int((j0[~y]>=0).sum()),n=len(te),ny=int(y.sum()),one=int((pk[cal]==1).sum()+(peak(d,RM)[te]==1).sum()),zero=int((pk[cal]==0).sum()+(peak(d,RM)[te]==0).sum()))
        for e in EPS:
            G=np.zeros(RC.shape); G[cal]=lg(RC[cal],e); H=np.zeros(RM.shape); H[te]=lg(RM[te],e); q=peak(d,G)
            u=tau_code(d,G,q,cal,.05); f=u is None
            if f: u=float(np.nextafter(q[cal[d.y[cal]==0]].max(),np.inf))
            j=first(d,H,te,u); r[f'{e:g}']=dict(E=dm(d,te[y],j[y]).sum(),fp=int((j[~y]>=0).sum()),ch=int((j!=j0).sum()),out=int(((j>=0)!=(j0>=0)).sum()),fail=int(f),merged=int(len(np.unique(pk[cal]))-len(np.unique(q[cal]))))
        o.append(r)
    return m,o
R_=Parallel(4)(delayed(cell)(m,s) for m in MOD if m!='cross' for s in range(nseed(m))); o={}
for m in MOD:
    a=[r for k,x in R_ if k==m for r in x]
    if not a: continue
    S=lambda k:float(sum(r[k] for r in a)); q=o[m]=dict(E=S('E')/S('ny'),fp=S('fp')/(S('n')-S('ny')),n=S('n'),peaks_at_1=S('one'),peaks_at_0=S('zero'))
    for e in EPS:
        T=lambda k:float(sum(r[f'{e:g}'][k] for r in a)); q[f'{e:g}']=dict(E=T('E')/S('ny'),fp=T('fp')/(S('n')-S('ny')),changed=T('ch'),changed_outcome=T('out'),fallback=T('fail'),merged=T('merged'))
    print(m,q,flush=True)
json.dump(o,open(ROOT+'/chk8.json','w'))

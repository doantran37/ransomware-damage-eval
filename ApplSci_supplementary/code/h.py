"""Shared harness: imports the released runner unchanged and adds protocols / threshold rules."""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,os; sys.path.insert(0,CODE+'/released')
import numpy as np, exp_all_patched as E
from exp_all_patched import RAN,BEN,Data,make_folds,rmx,conf,MODELS
EXCL='LockBit-20221006_16-38-01'
def load(W=0.5):
    d=Data([ROOT+f'/all_{W}.npz']); d.keep=np.array([EXCL not in r for r in d.rid]); 
    d.famt=np.array([next((r for r in RAN if r in a),a) for a in d.app]); return d
def folds_of(d,p,seed):
    OI=d.where('^orig'); C=np.array([i for i in d.where('^cel') if d.keep[i]])
    if p=='celfam':   # Celeron -> Celeron, family + benign program unseen (what Table 3/5 describe as hwonly)
        return [(f'celfam{k}',np.array([i for i in C if d.app[i] not in (RAN[k],BEN[k])]),np.array([i for i in C if d.app[i] in (RAN[k],BEN[k])])) for k in range(6)]
    if p=='famonly':  # verbatim logic of patches/patch_famonly.py
        rng=np.random.default_rng(1000+seed); ben=np.array([i for i in OI if d.y[i]==0],int); rng.shuffle(ben)
        hold=set(ben[:max(1,int(round(0.3*len(ben))))].tolist()); fo=[]
        for k in range(6):
            te=np.array(sorted([i for i in OI if d.app[i]==RAN[k]]+sorted(hold)),int)
            tr=np.array([i for i in OI if d.app[i]!=RAN[k] and i not in hold],int); fo.append((f'famonly{k}',tr,te))
        return fo
    return [(n,np.array([i for i in tr if d.keep[i]]),np.array([i for i in te if d.keep[i]])) for n,tr,te in make_folds(d,p,seed)]
def peak(d,RM): return RM[np.arange(d.N),np.maximum(d.L-1,0)]
def first(d,RM,idx,tau):
    a=RM[idx]>=tau; j=a.argmax(1); return np.where(a.any(1)&(j<d.L[idx]),j,-1)
def dm(d,idx,j,cum=None):
    c=d.CUMD if cum is None else cum; s=4096/1e6 if cum is None else 1e-6
    return np.where(j>=0,c[idx,np.maximum(j,0)],c[idx,-1])*s
def tau_code(d,RM,pk,cal,b,n=161):
    B=cal[d.y[cal]==0]; R=cal[d.y[cal]==1]
    if not len(B) or not len(R): return None
    t=np.unique(np.quantile(pk[cal],np.linspace(0,1,n))); fp=(pk[B][:,None]>=t).mean(0); ok=np.where(fp<=b)[0]
    if not len(ok): return None
    mb=[dm(d,R,first(d,RM,R,t[j])).mean() for j in ok]; return float(t[ok[int(np.argmin(mb))]])
def tau_ms(d,pk,cal,b):       # rule as written in Section 3.5
    s=np.unique(pk[cal[d.y[cal]==0]]); fp=np.array([(pk[cal[d.y[cal]==0]]>=t).mean() for t in s]); ok=np.where(fp<=b)[0]
    return float(s[ok[0]]) if len(ok) else None
def tau_above(d,pk,cal,b):    # Section 3.5 rule; infeasible budgets -> just above the largest benign score
    t=tau_ms(d,pk,cal,b); return t if t is not None else float(np.nextafter(np.float32(pk[cal[d.y[cal]==0]].max()),np.float32(9)))
def _skw(make,d,tr,seed,cols):   # same estimator and scaler as the released _sk_window; prediction batched over runs (identical output)
    from sklearn.preprocessing import StandardScaler
    Xw,yw=E.windows_of(d,tr,cols); sc=StandardScaler().fit(Xw); clf=make(seed).fit(sc.transform(Xw),yw)
    m=np.arange(d.T)[None,:]<d.L[:,None]; P=np.zeros((d.N,d.T),np.float32); P[m]=clf.predict_proba(sc.transform(d.X[m][:,cols]))[:,1]; return P
E._sk_window=_skw
from sklearn.ensemble import RandomForestClassifier as _RF
MODELS['rf']=lambda d,tr,s,c:_skw(lambda q:_RF(n_estimators=200,min_samples_leaf=5,n_jobs=1,random_state=q),d,tr,s,c)

"""Single- and two-threshold response replayed from the traces, unified strict (or out-of-fold) thresholds, protocol famvar. Saves per-run arrays for the intervals."""
from st import *; import pickle
feat=[ROOT+'/feat/'+str(x) for x in cv['files']]; R=np.where(np.isin(d.coh,['orig-i3','var-i3'])&(d.y==1))[0]; B=np.where((d.coh=='orig-i3')&(d.y==0))[0]; Lc=cv['L'][:,1::2]; Ltot=cv['L_total']
def expand(l,n): i=np.repeat(np.arange(len(l)),n); return l[i]+np.arange(len(i))-np.repeat(np.cumsum(n)-n,n)
_c={}
if os.path.exists(ROOT+'/disk7.npz'):   # precomputed from the write traces by dr7.py
    _q=np.load(ROOT+'/disk7.npz'); _c={tuple(map(int,x)):float(v) for x,v in zip(_q['k'],_q['v'])}
def disk(i,a,k):
    if a<0 or (k>=0 and k<=a): return 0.
    i,a,k=int(i),int(a),int(k) if k>=0 else -1
    if (i,a,k) not in _c:
        z=np.load(feat[i]); t=z['wt']; q=(t>=(a+1)*.5)&(t<((k+1)*.5 if k>=0 else 1e9)); _c[i,a,k]=len(np.unique(expand(z['wl'][q],z['wn'][q])))*512/1e6
    return _c[i,a,k]
loss=lambda i,j: (Lc[i,j] if j>=0 else Ltot[i])/1e6
_J={}
def J(m,b,mode):
    if (m,b,mode) not in _J:
        A=[];F=0
        for r in runs('famvar',m,b,mode): a=np.full(d.N,-2); a[r['I']]=r['J']; A.append(a); F+=r['fail'].sum()
        _J[m,b,mode]=(np.array(A),int(F))
    return _J[m,b,mode]
def policy(m,arm,kill,mode,dr=False):
    k=J(m,kill,mode)[0] if kill else None; a=J(m,arm,mode)[0] if arm else None; n=len(k if k is not None else a)
    no=np.full((n,d.N),-1); k=no if k is None else k; a=no if a is None else a
    eff=np.where((a>=0)&((k<0)|(a<=k)),a,k)
    L=np.array([[loss(i,eff[s,i]) for i in R] for s in range(n)]); T=(k[:,B]>=0).astype(float); Dk=np.array([[disk(i,a[s,i],k[s,i]) for i in B] for s in range(n)]) if arm else np.zeros((n,len(B)))
    o=dict(L=L,T=T,D=Dk,KR=(k[:,R]>=0),AR=(eff[:,R]>=0),AB=(a[:,B]>=0),fail=(J(m,kill,mode)[1] if kill else 0,J(m,arm,mode)[1] if arm else 0))
    if dr: o['DR']=np.array([[disk(i,a[s,i],k[s,i]) for i in R] for s in range(n)])
    return o
def line(o): t=o['T'].mean(1)*100; return f"L {o['L'].mean():.1f}±{o['L'].mean(1).std():.1f} | term {t.mean():.1f}% sd {t.std(ddof=1) if len(t)>1 else 0:.1f} max {t.max():.1f} | disk {o['D'].mean():.1f} | stopped {o['AR'].mean():.2f} killed {o['KR'].mean():.2f} | fail(kill,arm) {o['fail']}"
if __name__=='__main__':
    for m in sys.argv[1].split(','):
        for mode in ('strict','oof'):
            for a,k in ((None,.05),(None,.01),(None,.1),(None,.2),(.1,.01),(.1,.02),(.2,.01),(.2,.05)): print(m,mode,a,k,line(policy(m,a,k,mode)),flush=True)

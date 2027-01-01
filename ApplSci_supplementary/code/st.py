"""Unified evaluation. Every protocol: threshold from calibration runs that no contributing model was trained on and that are not test runs;
every fold kept; failed calibrations get the smallest float32 above the largest benign calibration score."""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys; sys.path.insert(0,CODE); from h import *; import functools
W_=float(os.environ.get('WIN','0.5')) if (os:=__import__('os')) else 0
d=load(W_); N=ROOT+'/nest/'; cv=dict(np.load(ROOT+'/curves.npz'))
MOD=('gbdt','mlp','rf','cnn','lstm','logreg','cross'); NM=dict(gbdt='Gradient boosting',mlp='Multilayer perceptron',rf='Random forest',cnn='Causal CNN',lstm='LSTM',logreg='Logistic regression',cross='Cross-stream rule')
nseed=lambda m:1 if m in('cross','logreg') else 10
@functools.lru_cache(12)
def bank(m,part,s,tag=''):
    f=f'{N}{tag}{m}_{part}_{s}.npz'; 
    if not os.path.exists(f): return None
    z=np.load(f); return {k:z[k] for k in z.files}
P2=[(RAN[k],BEN[k]) for k in range(6)]; ORI=d.where('^orig'); VAR=d.where('^var'); CEL=np.array([i for i in d.where('^cel') if d.keep[i]])
inp=lambda S,k: np.array([i for i in S if d.app[i] in P2[k]])
def folds(p,m,s,mode='strict',tag=''):
    """yields (test idx, test RM, cal idx, cal RM)"""
    if p in('fam','famvar','hw','cel','hwonly'):
        S=CEL if p in('hw','cel','hwonly') else ORI; b=bank(m,'cel' if p=='cel' else 'ext' if p=='hwonly' else 'core',s,tag)
        if b is None: return
        c='C' if p=='cel' else ''
        for k in range(6):
            te=inp(S,k); 
            if p=='famvar' and k==RAN.index('Conti'): te=np.sort(np.r_[te,VAR])
            RM=b['full'] if p=='hwonly' else b[f'{c}o{k}']; RC=np.zeros_like(RM); cal=[]
            for j in range(6):
                if j==k: continue
                q=inp(S,j)
                if p=='famvar' and j==RAN.index('Conti') : q=np.sort(np.r_[q,VAR])
                RC[q]=(b['full'] if p=='hwonly' else b[f'{c}i{min(j,k)}_{max(j,k)}'] if mode=='strict' else b[f'{c}o{j}'])[q]; cal.append(q)
            yield te,RM,np.sort(np.concatenate(cal)),RC
    elif p=='mix':
        b=bank(m,'ext',s,tag); a=bank(m,'core',s,tag)
        if b is None or a is None: return
        RC=np.zeros_like(b['mix'])
        for j in range(6): q=inp(ORI,j); RC[q]=a[f'o{j}'][q]
        yield folds_of(d,'mix',s)[0][2],b['mix'],ORI,RC
    elif p=='rand':
        b=bank(m,'ext',s,tag)
        if b is None: return
        tr=folds_of(d,'rand',s)[0][1]; RC=np.zeros_like(b['rand'])
        for q in range(5): h=np.setdiff1d(tr,b[f'tr_rand_in{q}']); RC[h]=b[f'rand_in{q}'][h]
        yield folds_of(d,'rand',s)[0][2],b['rand'],np.sort(tr),RC
def ev(p,m,s,b=.05,mode='strict',tag=''):
    I=[];J=[];K=[];F=[];Tm=[]
    for k,(te,RM,cal,RC) in enumerate(folds(p,m,s,mode,tag)):
        pk=peak(d,RC); t=tau_code(d,RC,pk,cal,b); f=t is None
        if f: t=float(np.nextafter(np.float32(pk[cal[d.y[cal]==0]].max()),np.float32(9)))
        I.append(te);J.append(first(d,RM,te,t));K.append(np.full(len(te),k));F.append(f);Tm.append(peak(d,RM)[te])
    if not I: return None
    return dict(I=np.concatenate(I),J=np.concatenate(J),K=np.concatenate(K),fail=np.array(F),pk=np.concatenate(Tm))
def cross_sec(j): return (j+1)*W_
def runs(p,m,b=.05,mode='strict',tag=''): return [r for r in (ev(p,m,s,b,mode,tag) for s in range(nseed(m) if p!='rand' else 10 if nseed(m)>1 else 1)) if r is not None]
def summ(p,m,b=.05,mode='strict',tag='',drop=False):
    o=[];fails=0;nf=0
    for r in runs(p,m,b,mode,tag):
        I,J,K=r['I'],r['J'],r['K']; fails+=r['fail'].sum(); nf+=len(r['fail'])
        if drop:
            q=~r['fail'][K]; I,J,K,pk=I[q],J[q],K[q],r['pk'][q]
            if not len(I) or not (d.y[I]==1).any(): continue
        else: pk=r['pk']
        y=d.y[I]==1; e=dm(d,I[y],J[y]); fam=np.array([e[d.famt[I[y]]==f].mean() if (d.famt[I[y]]==f).any() else np.nan for f in RAN]); bn=np.array([(J[~y][d.app[I[~y]]==q]>=0).mean() if (d.app[I[~y]]==q).any() else np.nan for q in BEN])
        o.append((E.auc_exec(r['pk'] if not drop else pk,d.y[I],np.arange(len(I))),(J[y]>=0).mean(),(J[~y]>=0).mean(),e.mean(),np.median(e),(cross_sec(J[y][J[y]>=0])).mean() if (J[y]>=0).any() else np.nan,fam,bn,y.sum()))
    if not o: return None
    g=lambda i:np.array([x[i] for x in o],float); fa=np.array([x[6] for x in o]); bn=np.array([x[7] for x in o])
    import warnings; warnings.simplefilter('ignore')
    return dict(auc=g(0).mean(),det=g(1).mean(),fp=g(2).mean(),fpsd=g(2).std(),E=g(3).mean(),sd=g(3).std(),med=g(4).mean(),t=np.nanmean(g(5)),fam=np.nanmean(fa,0),ben=np.nanmean(bn,0),n=len(o),fail=int(fails),nf=int(nf),nex=g(8).mean(),Es=g(3))
f1=lambda r:'none' if r is None else f"AUC {r['auc']:.3f} det {r['det']:.2f} FP {r['fp']:.3f} E {r['E']:.1f}±{r['sd']:.1f} med {r['med']:.1f} t {r['t']:.1f} fail {r['fail']}/{r['nf']} n{r['n']} | "+' '.join(f'{x:.1f}' for x in r['fam'])
if __name__=='__main__':
    for p in sys.argv[2].split(','):
        for m in sys.argv[1].split(','): print(p,m,f1(summ(p,m)),flush=True)

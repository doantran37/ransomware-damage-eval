"""Checks behind revision 7: (a) what a calibration failure is, (b) threshold taken from every observed calibration score instead of the 161-quantile grid,
(c) snapshot and termination separately, (d) size of E against L."""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import os; os.environ.setdefault('M','gbdt'); from res4b import *
MM=('gbdt','mlp','rf','cnn','lstm','logreg','cross'); o={}
NA=lambda pk,cal: float(np.nextafter(np.float32(pk[cal[d.y[cal]==0]].max()),np.float32(9)))
def pick(RC,pk,cal,b,t):
    B=cal[d.y[cal]==0]; R_=cal[d.y[cal]==1]; fp=(pk[B][:,None]>=t).mean(0); ok=np.where(fp<=b)[0]
    if not len(ok): return None
    return t[ok[int(np.argmin([dm(d,R_,first(d,RC,R_,t[j])).mean() for j in ok]))]]
def grid(m):
    o={}
    f=[]; E0=[];E1=[];F0=[];F1=[];nf=0; dif=0; ex=[]; tot=0; dt=0
    for s in range(nseed(m)):
        e0=[];e1=[];e2=[];b0=[];b1=[];b2=[]
        for te,RM,cal,RC in folds('fam',m,s):
            pk=peak(d,RC); B=cal[d.y[cal]==0]; Rr=cal[d.y[cal]==1]; t=tau_code(d,RC,pk,cal,.05); top=pk[cal].max()
            if t is None:
                t=NA(pk,cal); f.append(((pk[B]==top).sum(),(pk[Rr]==top).sum(),(pk[Rr]>=t).sum(),float(top),len(B)))
            u=pick(RC,pk,cal,.05,np.unique(pk[cal])); nf+=u is None; u=NA(pk,cal) if u is None else u
            x=te[d.y[te]==1]; z=te[d.y[te]==0]; 
            e0+=list(dm(d,x,first(d,RM,x,t))); e1+=list(dm(d,x,first(d,RM,x,u))); b0+=list(first(d,RM,z,t)>=0); b1+=list(first(d,RM,z,u)>=0)
        E0.append(np.mean(e0));E1.append(np.mean(e1));F0.append(np.mean(b0));F1.append(np.mean(b1)); pass
    o[f'fail|{m}']=[[float(y) for y in x] for x in f]; o[f'grid|{m}']=dict(E161=float(np.mean(E0)),Eobs=float(np.mean(E1)),fp161=float(np.mean(F0)),fpobs=float(np.mean(F1)),fail161=len(f),failobs=nf)
    print(m,o[f'grid|{m}'],flush=True); print('  failures (benign at top, ransomware at top, ransomware>=fallback, top, nB)',f,flush=True)
    return o
from joblib import Parallel,delayed
for q_ in Parallel(4)(delayed(grid)(m) for m in MM): o.update(q_)
fr=[np.where(d.famt[R]==f)[0] for f in RAN]
for m in ('gbdt','mlp','rf','cnn','lstm','logreg'):
    for a,k in ((None,.05),(.1,.01),(.2,.01)):
        q=policy(m,a,k,'strict'); KR=q['KR']; AR=q['AR']; miss=1-KR.mean(1)
        x=1-KR.mean(0); fam=[float(x[i].mean()) for i in fr]; 
        r=dict(miss=float(miss.mean()),sd=float(miss.std()),mx=float(miss.max()),ci=boot([x[i].sum() for i in fr],[len(i) for i in fr]),fam=fam,none=float(1-AR.mean()),snaponly=float((AR&~KR).mean()),L=float(q['L'].mean()),disk=float(q['D'].mean()),Lmiss=float(q['L'][~KR].mean()) if (~KR).any() else None)
        o[f'miss|{m}|{a}|{k}']=r; print(m,a,k,{y:(np.round(v,3) if v is not None else None) for y,v in r.items()},flush=True)
for m in MM:
    e=[];l=[]
    for r in runs('famvar',m):
        y=d.y[r['I']]==1; I=r['I'][y]; J_=r['J'][y]; e.append(dm(d,I,J_)); l.append([loss(i,j) for i,j in zip(I,J_)])
    e=np.mean(e,0); l=np.mean(l,0); o[f'abs|{m}']=dict(E=float(e.mean()),L=float(l.mean()),ratio=float(l.mean()/e.mean()),mad=float(np.median(np.abs(l-e))),medratio=float(np.median(l[e>0]/e[e>0]))); print(m,o[f'abs|{m}'])
json.dump(o,open(ROOT+'/chk7.json','w'))

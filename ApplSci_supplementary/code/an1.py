import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,glob,json,collections; sys.path.insert(0,CODE); from h import *
d=load(); S=ROOT+'/scores/'; cv=dict(np.load(ROOT+'/curves.npz')); ST=2  # curve sampled at 0.25 s -> 0.5 s windows
Q={k:cv[k][:,1::2] for k in cv if cv[k].ndim==2}
def sc(m,p,s,tag=''): 
    f=f'{S}{tag}{m}_{p}_{0 if m=="cross" else s}.npz'; return np.load(f) if os.path.exists(f) else None
def ev(m,p,s,b=0.05,rule=tau_code,mode='oof',tag=''):
    """returns idx, crossing window, tau per execution; follows the released evaluate() incl. borrowed thresholds"""
    z=sc(m,p,s,tag)
    if z is None: return None
    RM,fold=z['RM'],z['fold']; pk=peak(d,RM); T=np.where((fold>=0)&d.keep)[0]; I=[];J=[];K=[]; call=lambda R,P,c:(rule(d,R,P,c,b) if rule is tau_code else rule(d,P,c,b))
    single=p in('rand','hwonly','mix')
    if single:
        q=sc(m,'fam',s,tag); r2=q['RM']; t=call(r2,peak(d,r2),np.where(q['fold']>=0)[0]); taus={0:t}
    for k in range(int(fold.max())+1):
        te=z[f'te{k}'] if p=='famonly' else T[fold[T]==k]
        if not single:
            if mode=='oof': t=call(RM,pk,T[fold[T]!=k])
            else:
                RC=np.zeros_like(RM); cal=[]
                for j in range(6):
                    if j!=k: RC[z[f'te{j}']]=z[f'c{k}_{j}']; cal+=list(z[f'te{j}'])
                t=call(RC,peak(d,RC),np.array(sorted(cal)))
            if t is None: continue
        elif taus[0] is None: return None
        else: t=taus[0]
        I.append(te);J.append(first(d,RM,te,t));K.append(np.full(len(te),k))
    if not I: return None
    return np.concatenate(I),np.concatenate(J),np.concatenate(K),RM
def summ(m,p,b=0.05,rule=tau_code,mode='oof',tag='',n=10):
    out=[]
    for s in range(1 if m=='cross' else n):
        r=ev(m,p,s,b,rule,mode,tag)
        if r is None: continue
        I,J,K,RM=r; y=d.y[I]==1; e=dm(d,I[y],J[y]); T=np.where((sc(m,p,s,tag)['fold']>=0)&d.keep)[0]
        fm={f:e[d.famt[I[y]]==f].mean() for f in RAN if (d.famt[I[y]]==f).any()}
        out.append((E.auc_exec(peak(d,RM),d.y,T),(J[y]>=0).mean(),(J[~y]>=0).mean(),e.mean(),np.median(e),(J[y][J[y]>=0]*.5).mean(),fm,len(I)))
    if not out: return None
    r=dict(auc=np.mean([o[0] for o in out]),det=np.mean([o[1] for o in out]),fp=np.mean([o[2] for o in out]),E=np.mean([o[3] for o in out]),sd=np.std([o[3] for o in out]),med=np.mean([o[4] for o in out]),lat=np.mean([o[5] for o in out]),n=len(out),nex=np.mean([o[7] for o in out]))
    r['fam']={f:np.mean([o[6][f] for o in out if f in o[6]]) for f in RAN if any(f in o[6] for o in out)}
    return r
fmt=lambda r: 'none' if r is None else f"AUC {r['auc']:.3f} det {r['det']:.2f} FP {r['fp']:.3f} E {r['E']:.1f}±{r['sd']:.1f} med {r['med']:.1f} t {r['lat']:.1f}s seeds {r['n']} nex {r['nex']:.0f} | "+' '.join(f'{k[:4]}={v:.1f}' for k,v in r['fam'].items())

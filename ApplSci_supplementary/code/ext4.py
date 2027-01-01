"""units, E-L agreement, equal realised FP under the unified evaluation -> ext4.json"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
from st import *; import json; from scipy.stats import spearmanr
Q={k:cv[k][:,1::2] for k in cv if cv[k].ndim==2}; o={}
have=[m for m in (os.environ['M'].split(',') if 'M' in os.environ else MOD) if os.path.exists(f'{N}{m}_ext_{0 if nseed(m)==1 else 9}.npz')]
for m in ('gbdt','mlp'):
    for p in ('fam','hwonly','hw','cel'):
        a=collections.defaultdict(list) if 'collections' in globals() else __import__('collections').defaultdict(list)
        for r in runs(p,m):
            y=d.y[r['I']]==1
            for k in ('ops0.8','ops0.9','ops0.95','byt0.9','uni0.9','L'): 
                c=Q[k]; i=r['I'][y]; j=r['J'][y]; s=1e-6; end=c[i,-1] if k!='L' else cv['L_total'][i]
                a[k].append((np.where(j>=0,c[i,np.maximum(j,0)],end)*s).mean())
        if a: o[f'units|{m}|{p}']={k:float(np.mean(v)) for k,v in a.items()}
R=np.isin(d.coh,['orig-i3','var-i3'])&(d.y==1)
for tag in ('','noent_'):
    for m in have:
        X=[]
        for r in runs('famvar',m,tag=tag):
            q=R[r['I']]; i=r['I'][q]; j=r['J'][q]; s=np.argsort(i); X.append((i[s],dm(d,i,j)[s],(np.where(j>=0,Q['L'][i,np.maximum(j,0)],cv['L_total'][i])/1e6)[s]))
        if not X or (tag and m not in('gbdt','mlp')): continue
        e=np.mean([x[1] for x in X],0); l=np.mean([x[2] for x in X],0); f=d.famt[X[0][0]]; fe=[e[f==g].mean() for g in RAN]; fl=[l[f==g].mean() for g in RAN]
        o[f'el|{tag}{m}']=dict(E=float(e.mean()),L=float(l.mean()),rho=float(spearmanr(e,l)[0]),rho6=float(spearmanr(fe,fl)[0]))
for m in have:
    for q in (0,1,2):
        z=[]
        for s in range(nseed(m)):
            e=[];h=[]
            for te,RM,cal,RC in folds('fam',m,s):
                pk=peak(d,RM); v=np.sort(pk[te[d.y[te]==0]])[::-1]; t=np.nextafter(np.float32(v[q]),np.float32(9)); x=te[d.y[te]==1]; j=first(d,RM,x,t); e+=list(dm(d,x,j)); h+=list(j>=0)
            z.append((np.mean(e),np.mean(h)))
        z=np.array(z); o[f'eq|{m}|{q}']=dict(E=float(z[:,0].mean()),sd=float(z[:,0].std()),det=float(z[:,1].mean()))
json.dump(o,open(ROOT+'/ext4.json','w'))
for k,v in o.items(): print(k,{a:round(b,2) for a,b in v.items()})

"""All numbers of the unified evaluation -> res4.json"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
from pol import *; import itertools,json
IX=np.array(list(itertools.product(range(6),repeat=6)),dtype=np.int8)
def boot(num,den=None):   # num: 6 cluster sums (or means), den: cluster counts
    num=np.asarray(num,float); den=np.ones(6) if den is None else np.asarray(den,float); v=num[IX].sum(1)/den[IX].sum(1); return [float(x) for x in np.percentile(v,[2.5,97.5])]
SG=np.array(list(itertools.product((1,-1),repeat=6)))
def flip(x): x=np.asarray(x,float); s=(SG*x).mean(1); return float((np.abs(s)>=abs(x.mean())-1e-12).mean())
R4=json.load(open(ROOT+'/res4.json')); ONLY=os.environ['M'].split(',')
have=ONLY
def pack(p,m,**k):
    r=summ(p,m,**k)
    if r is None: return None
    o={a:(float(r[a])) for a in ('auc','det','fp','fpsd','E','sd','med','t','n','fail','nf','nex')}; o['fam']=[float(x) for x in r['fam']]; o['ben']=[float(x) for x in r['ben']]
    if np.isfinite(r['fam']).all(): o['Eci']=boot(r['fam'])
    if np.isfinite(r['ben']).all(): o['FPci']=boot(r['ben'])
    return o
if __name__=='__main__':
    for p in ('fam','famvar','hw','hwonly','mix','rand','cel'):
        for m in have: 
            r=pack(p,m)
            if r: R4[f'{p}|{m}|strict']=r
    for p in ('fam','famvar','hw'):
        for m in have: R4[f'{p}|{m}|oof']=pack(p,m,mode='oof')
    for m in ():
        r=pack('cel',m,mode='oof')
        if r: R4[f'cel|{m}|oof']=r
    for b in (.01,.02,.05,.1,.2):
        for m in have:
            for mode in ('strict','oof'):
                R4[f'b{b}|{m}|{mode}']=pack('fam',m,b=b,mode=mode); R4[f'b{b}|{m}|{mode}|drop']=pack('fam',m,b=b,mode=mode,drop=True)
    for tag in ('nox1_','nox2_','nox12_','noent_','no21_') if os.environ.get('TAGS') else ():
        for m in ('gbdt','mlp','cnn'):
            r=pack('fam',m,tag=tag)
            if r and r['n']==10: R4[f'{tag}|{m}']=r
    g=np.array(R4['fam|gbdt|strict']['fam'])
    for m in have:
        x=np.array(R4[f'fam|{m}|strict']['fam'])-g
        if m!='gbdt': R4[f'diff|{m}']=dict(d=float(x.mean()),ci=boot(x),p=flip(x),better=int((x>0).sum()))
    for m in have:
        for mode in ('strict','oof'):
            x=np.array(R4[f'hw|{m}|{mode}']['fam'])-np.array(R4[f'hwonly|{m}|strict']['fam']); R4[f'hwdiff|{m}|{mode}']=dict(d=float(x.mean()),ci=boot(x),p=flip(x))
        x=np.array(R4[f'fam|{m}|strict']['fam'])-np.array(R4[f'fam|{m}|oof']['fam']); R4[f'caldiff|{m}']=dict(d=float(x.mean()),ci=boot(x),p=flip(x))
    json.dump(R4,open(ROOT+'/res4.json','w'))
    # policies
    PO=json.load(open(ROOT+'/pol4.json'))
    fr=[np.where(d.famt[R]==f)[0] for f in RAN]; bb=[np.where(d.app[B]==q)[0] for q in BEN]
    for m in [m for m in have if m!='cross']:
        for mode in ('strict','oof'):
            c={}
            for a,k in ((None,.05),(.1,.01),(.1,.02),(.2,.01),(None,.01),(None,.02),(None,.1),(None,.2)):
                o=policy(m,a,k,mode); c[a,k]=o; t=o['T'].mean(1)*100; lm=o['L'].mean(0)
                PO[f'{m}|{mode}|{a}|{k}']=dict(L=float(o['L'].mean()),Lsd=float(o['L'].mean(1).std()),Lfam=float(np.mean([lm[i].mean() for i in fr])),term=float(t.mean()),tsd=float(t.std(ddof=1)) if len(t)>1 else 0,tmax=float(t.max()),disk=float(o['D'].mean()),stop=float(o['AR'].mean()),kill=float(o['KR'].mean()),fail=[int(x) for x in o['fail']],prog=[int(o['T'][:,i].sum()) for i in bb],famL=[float(lm[i].mean()) for i in fr],
                  Lci=boot([lm[i].sum() for i in fr],[len(i) for i in fr]),tci=[100*x for x in boot([o['T'].mean(0)[i].mean() for i in bb])],dci=boot([o['D'].mean(0)[i].mean() for i in bb]))
            for a,k in ((.1,.01),(.1,.02),(.2,.01)):
                u,v=c[a,k],c[None,.05]; x=(u['L']-v['L']).mean(0); y=(u['T']-v['T']).mean(0)*100
                PO[f'{m}|{mode}|{a}|{k}|delta']=dict(L=float(x.mean()),Lci=boot([x[i].sum() for i in fr],[len(i) for i in fr]),term=float(y.mean()),tci=boot([y[i].mean() for i in bb]))
    json.dump(PO,open(ROOT+'/pol4.json','w')); print('ok',have)

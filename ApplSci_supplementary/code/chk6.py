"""(a) execution- and family-weighted policy differences, (b) alarms actually raised by the post-hoc thresholds of Table 7"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import os, collections; os.environ.setdefault('M','gbdt'); from res4b import *
P=json.load(open(ROOT+'/pol4.json')); o={}
fr=[np.where(d.famt[R]==f)[0] for f in RAN]; w=np.array([len(i) for i in fr])
for m in ('gbdt','mlp','rf','cnn','lstm','logreg'):
    for c in ('strict','oof'):
        for a,k in ((.1,.01),(.2,.01)):
            q=P[f'{m}|{c}|{a}|{k}']; s=P[f'{m}|{c}|None|0.05']; x=np.array(q['famL'])-np.array(s['famL']); z=P[f'{m}|{c}|{a}|{k}|delta']
            ex=(x*w).sum()/w.sum(); ci=boot(x*w,w); assert abs(ex-z['L'])<1e-6 and np.allclose(ci,z['Lci'])
            o[f'dl|{m}|{c}|{a}|{k}']=dict(ex=ex,exci=ci,fam=float(x.mean()),famci=boot(x),x=[float(v) for v in x])
            if a==.1: print(m,c,'exec %.1f'%ex,np.round(ci,1),'| family %.1f'%x.mean(),np.round(boot(x),1),np.round(x,1))
print('family counts',w)
for m in MOD:
    for q in (0,1,2):
        n=collections.Counter(); tb=0; tr=0
        for s in range(nseed(m)):
            for te,RM,cal,RC in folds('fam',m,s):
                pk=peak(d,RM); b=te[d.y[te]==0]; v=np.sort(pk[b])[::-1]; t=np.nextafter(np.float32(v[q]),np.float32(9)); got=int((first(d,RM,b,t)>=0).sum()); n[got]+=1; tb+=len(np.unique(v))<len(v); tr+=int(got!=q)
        o[f'alarms|{m}|{q}']=dict(n); print(m,q,'alarms:',dict(n),'folds with any tied benign',tb,'missed target',tr)
json.dump(o,open(ROOT+'/chk6.json','w'))

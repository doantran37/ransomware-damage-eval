"""Celeron test: which model scores the test executions, crossed with which calibration sets the threshold (b = 5 %)"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
from st import *; import json
o={}
for m in ('gbdt','mlp','rf','cnn'):
    for a in ('hwonly','hw'):
        for b in ('hwonly','hw'):
            Es=[];Fp=[];De=[];fam=[]
            for s in range(10):
                A=list(folds('hwonly' if a=='hwonly' else 'hw',m,s)); B=list(folds('hwonly' if b=='hwonly' else 'hw',m,s)); e=[];f=[];h=[];g=[]
                for (te,RM,_,_),(t2,_,cal,RC) in zip(A,B):
                    assert (te==t2).all(); pk=peak(d,RC); t=tau_code(d,RC,pk,cal,.05)
                    if t is None: t=float(np.nextafter(np.float32(pk[cal[d.y[cal]==0]].max()),np.float32(9)))
                    j=first(d,RM,te,t); y=d.y[te]==1; x=dm(d,te[y],j[y]); e+=list(x); g.append(x.mean()); h+=list(j[y]>=0); f+=list(j[~y]>=0)
                Es.append(np.mean(e));Fp.append(np.mean(f));De.append(np.mean(h));fam.append(g)
            o[f'{m}|{a}|{b}']=dict(E=float(np.mean(Es)),sd=float(np.std(Es)),fp=float(np.mean(Fp)),det=float(np.mean(De)),fam=[float(x) for x in np.mean(fam,0)]); print(m,'test by',a,'tau by',b,{k:round(v,3) for k,v in o[f'{m}|{a}|{b}'].items() if k!='fam'},flush=True)
json.dump(o,open(ROOT+'/swap4.json','w'))

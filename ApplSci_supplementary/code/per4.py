import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
# periodic snapshots with the released simulator on the 190 replay traces (no detector involved)
from st import *; import json; sys.path.insert(0,CODE+'/released'); import snap_sim3 as S3
R=[i for i in range(d.N) if d.coh[i] in('orig-i3','var-i3')]; o={}
for i in R:
    z=np.load(ROOT+'/feat/'+str(cv['files'][i])); w=list(zip(z['wt'].tolist(),z['wl'].tolist(),(z['wn']*512).tolist())); w.sort()
    o[i]={str(p):[S3.simulate(w,policy='per',period=p,keep=1)[k] for k in('perm','peak')] for p in(5.,30.)}; o[i]['y']=int(d.y[i])
json.dump(o,open(ROOT+'/per4.json','w'))
for p in('5.0','30.0'): print(p,np.mean([v[p][0] for v in o.values() if v['y']]),np.mean([v[p][1] for v in o.values() if v['y']]),np.mean([v[p][1] for v in o.values() if not v['y']]))

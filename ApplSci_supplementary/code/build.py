import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import glob,os,numpy as np,sys
RAN=["Conti","Darkside","LockBit","REvil","Ryuk","WannaCry"]
COH={'original__i3-gen12__ddr4-2133-16g':'orig-i3','variants__i3-gen12__ddr4-2133-16g':'var-i3','original__celeron-gen6__ddr4-2133-16g':'cel-2133','original__celeron-gen6__ddr4-1600-16g':'cel-1600','mix__i3-gen12__ddr4-2133-16g':'mix'}
order={c:i for i,c in enumerate(['orig-i3','var-i3','cel-2133','cel-1600','mix'])}
rows=[]
for f in glob.glob(ROOT+'/feat/*.npz'):
    a=os.path.basename(f)[:-4].split('__'); rows.append((order[COH['__'.join(a[:3])]],a[3],a[4],COH['__'.join(a[:3])],f))
rows.sort(); print(len(rows),{c:sum(r[3]==c for r in rows) for c in order})
curv=[k+c for k in ('ops','byt','uni') for c in ('0.8','0.9','0.95')]+['L','all']
o={}; Z=[np.load(r[4]) for r in rows]
for W in (0.25,0.5,1.0,2.0):
    np.savez(ROOT+'/all_%s.npz'%W,X=np.stack([z[f'X{W}'] for z in Z]),D=np.stack([z[f'D{W}'] for z in Z]),L=np.array([int(z[f'L{W}']) for z in Z]),
      y=np.array([int(any(q in r[1] for q in RAN)) for r in rows]),app=np.array([r[1] for r in rows]),coh=np.array([r[3] for r in rows]),rid=np.array([r[2] for r in rows]),W=W)
np.savez(ROOT+'/curves.npz',**{k:np.stack([z[k] for z in Z]) for k in curv},L_total=np.array([float(z['L_total']) for z in Z]),wtot=np.array([float(z['wtot']) for z in Z]),nread=np.array([int(z['nread']) for z in Z]),files=np.array([r[4] for r in rows]))

"""One cross-fitted score bank per model and seed; every protocol of the unified strict evaluation is read from it.
o{k}: trained on orig-i3 without pair k; i{a}_{b}: without pairs a and b; full: all orig-i3; mix: mix protocol; rand*, C*: see below. All runs are scored."""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,os,time; os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,CODE); from h import *
from joblib import Parallel,delayed
OUT=ROOT+'/nest/'
def sets(d,s,parts):
    t={}; f=folds_of(d,'fam',s); 
    if 'core' in parts:
        for k in range(6): t[f'o{k}']=f[k][1]
        for a in range(6):
            for b in range(a+1,6): t[f'i{a}_{b}']=np.intersect1d(f[a][1],f[b][1])
    if 'ext' in parts:
        t['full']=folds_of(d,'hwonly',s)[0][1]; t['mix']=folds_of(d,'mix',s)[0][1]
        tr=folds_of(d,'rand',s)[0][1]; t['rand']=tr; rng=np.random.default_rng(500+s); g=np.zeros(len(tr),int)
        for y in (0,1): i=np.where(d.y[tr]==y)[0]; rng.shuffle(i); g[i]=np.arange(len(i))%5
        for q in range(5): t[f'rand_in{q}']=tr[g!=q]
    if 'cel' in parts:
        c=folds_of(d,'celfam',s)
        for k in range(6): t[f'Co{k}']=c[k][1]
        for a in range(6):
            for b in range(a+1,6): t[f'Ci{a}_{b}']=np.intersect1d(c[a][1],c[b][1])
    return t
def cell(m,s,part,cols,tag,W):
    out=f'{OUT}{tag}{m}_{part}_{s}.npz'
    if os.path.exists(out): return
    d=load(W); r={}
    for n,tr in sets(d,s,[part]).items(): r[n]=rmx(conf(MODELS[m](d,np.sort(tr),s,cols)),d.L).astype(np.float32); r['tr_'+n]=np.sort(tr)
    np.savez_compressed(out+'.tmp.npz',**r); os.replace(out+'.tmp.npz',out)
if __name__=='__main__':
    import argparse; a=argparse.ArgumentParser(); a.add_argument('--m',nargs='+');a.add_argument('--part',nargs='+');a.add_argument('--s',type=int,default=10);a.add_argument('--drop',default='');a.add_argument('--tag',default='');a.add_argument('--W',type=float,default=0.5)
    a=a.parse_args(); os.makedirs(OUT,exist_ok=True); cols=[c for c in range(24) if str(c) not in a.drop.split(',')]
    E._CFG={f'{m}|{k}':dict(d=32,l=2,lr=1e-3) for m in ('cnn','lstm','transformer') for k in range(6)}
    t=time.time(); Parallel(4)(delayed(cell)(m,s,p,cols,a.tag,a.W) for m in a.m for p in a.part for s in range(a.s if m not in('cross','logreg') else 1)); print('done',vars(a),round(time.time()-t),flush=True)

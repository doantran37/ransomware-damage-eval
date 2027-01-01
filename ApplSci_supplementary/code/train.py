import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import sys,os,time; os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,CODE); from h import *
from joblib import Parallel,delayed
def cell(model,p,s,strict,cols,tag,W):
    out=ROOT+f'/scores/{tag}{model}_{p}_{s}.npz'
    if os.path.exists(out): return
    d=load(W); fo=folds_of(d,p,s); RM=np.zeros((d.N,d.T),np.float32); fold=np.full(d.N,-1,np.int8); pf={}
    fit=lambda tr: rmx(conf(MODELS[model](d,tr,s,cols)),d.L)
    for k,(n,tr,te) in enumerate(fo):
        r=fit(tr); RM[te]=r[te]; fold[te]=k; pf[f'te{k}']=te; pf[f'r{k}']=r[te]
    if strict:
        for a in range(6):
            for b in range(a+1,6):
                tr=np.intersect1d(fo[a][1],fo[b][1]); r=fit(tr)
                pf[f'c{a}_{b}']=r[fo[b][2]]; pf[f'c{b}_{a}']=r[fo[a][2]]   # calibrating a with fold b, and vice versa
    np.savez_compressed(out+'.tmp.npz',RM=RM,fold=fold,**pf); os.replace(out+'.tmp.npz',out)
if __name__=='__main__':
    import argparse; a=argparse.ArgumentParser(); a.add_argument('--m',nargs='+');a.add_argument('--p',nargs='+');a.add_argument('--s',type=int,default=10);a.add_argument('--strict',nargs='*',default=[]);a.add_argument('--drop',default='');a.add_argument('--tag',default='');a.add_argument('--W',type=float,default=0.5);a.add_argument('--j',type=int,default=4)
    a=a.parse_args(); os.makedirs(ROOT+'/scores',exist_ok=True); cols=[c for c in range(24) if str(c) not in a.drop.split(',')]
    if any(m in('cnn','lstm','transformer') for m in a.m):
        E._CFG={f'{m}|{k}':dict(d=32,l=2,lr=1e-3) for m in a.m for k in range(6)}
    t=time.time(); Parallel(a.j)(delayed(cell)(m,p,(0 if m=='cross' else s),p in a.strict,cols,a.tag,a.W) for p in a.p for s in range(a.s) for m in a.m if not(m=='cross' and s)); print('done',a.m,a.p,round(time.time()-t))

"""Retained pre-images for every (execution, arming window, termination window) met by the policies -> disk7.npz, and storage during attacks -> dr7.json"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import os; os.environ.setdefault('M','gbdt'); from res4b import *; from joblib import Parallel,delayed
MM=('gbdt','mlp','rf','cnn','lstm','logreg'); need=set()
def ak(m,a,k,mode): return J(m,a,mode)[0],J(m,k,mode)[0]
for m in MM:
    for mode in ('strict','oof'):
        for a,k in ((.1,.01),(.1,.02),(.2,.01)):
            A,K=ak(m,a,k,mode)
            for i in (np.r_[B,R] if mode=='strict' and k==.01 else B):
                for s in range(len(A)):
                    x,y=int(A[s,i]),int(K[s,i])
                    if x>=0 and not (y>=0 and y<=x): need.add((int(i),x,y if y>=0 else -1))
by=collections.defaultdict(list) if 'collections' in globals() else __import__('collections').defaultdict(list)
for i,x,y in need: by[i].append((x,y))
print(len(need),len(by),flush=True)
def one(i,L):   # distinct 512-B blocks written in windows x+1..y (y=-1: to the end)
    z=np.load(feat[i]); w=np.floor(z['wt']*2).astype(np.int64); m=min(x for x,_ in L)+1; q=w>=m; wl=z['wl'][q]; wn=z['wn'][q]; w=w[q]
    b=expand(wl,wn); key=np.unique(b.astype(np.int64)*100000+np.repeat(w,wn)); b=key//100000; w=key%100000; o=[]
    for x in sorted({x for x,_ in L}):
        g=w>x; bb=b[g]; ww=w[g]; f=np.ones(len(bb),bool); f[1:]=bb[1:]!=bb[:-1]; c=np.cumsum(np.bincount(ww[f],minlength=2000)) if len(bb) else np.zeros(2000)
        for u,y in L:
            if u==x: o.append((i,x,y,int(c[y] if y>=0 else c[-1])*512/1e6))
    return o
r=[x for y in Parallel(3)(delayed(one)(i,L) for i,L in by.items()) for x in y]; np.savez_compressed(ROOT+'/disk7.npz',k=np.array([x[:3] for x in r],np.int32),v=np.array([x[3] for x in r]))
C={x[:3]:x[3] for x in r}; o={}
f=lambda i,x,y: 0. if x<0 or (y>=0 and y<=x) else C[int(i),int(x),int(y) if y>=0 else -1]
P0=json.load(open(ROOT+'/pol4.json'))
for m in MM:
    for a in (.1,.2):
        A,K=ak(m,a,.01,'strict'); g=lambda S:float(np.mean([[f(i,A[s,i],K[s,i]) for i in S] for s in range(len(A))])); o[f'{m}|{a}']=dict(atk=g(R),ben=g(B)); assert abs(o[f'{m}|{a}']['ben']-P0[f'{m}|strict|{a}|0.01']['disk'])<1e-6; print(m,a,o[f'{m}|{a}'],flush=True)
p=json.load(open(ROOT+'/per4.json'))
for T in ('5.0','30.0'):
    r=[v[T] for v in p.values() if v['y']==1]; b=[v[T] for v in p.values() if v['y']==0]; o['per|'+T]=dict(L=float(np.mean([x[0] for x in r])),atk=float(np.mean([x[1] for x in r])),ben=float(np.mean([x[1] for x in b]))); print(T,o['per|'+T])
json.dump(o,open(ROOT+'/dr7.json','w'))
